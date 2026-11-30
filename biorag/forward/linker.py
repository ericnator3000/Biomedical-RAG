"""Entity linker (contract C5): text -> UMLS concept IDs.

Pipeline per query:
  1. Candidate spans from scispaCy NER (+ abbreviation long forms), plus a greedy
     longest-match pass of the concept dictionary over the tokens (catches what NER misses).
  2. Exact dictionary hit -> score 1.0; otherwise SapBERT nearest neighbour over all
     concept names (preferred name + synonyms).
  3. Keep score >= threshold, resolve overlapping spans, dedupe by concept_id.

Public API (spec):
    link(text) -> list[LinkedEntity]
    normalize(name) -> str | None
Additive helper for Person 3's extractor:
    normalize_many(names) -> list[str | None]

Heavy dependencies (torch, transformers, spacy) are imported lazily so the module can be
imported, and tested with injected fakes, without them.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol, Sequence

import numpy as np
import pandas as pd

from biorag.common.schema import LinkedEntity

SAPBERT_MODEL = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"
SCISPACY_MODEL = "en_core_sci_md"
INDEX_FILE = "sapbert_index.npy"
NAMES_FILE = "sapbert_names.parquet"
META_FILE = "sapbert_meta.json"
MAX_NGRAM = 6
_SEARCH_CHUNK = 200_000
_CACHE_MAX = 200_000

_WS = re.compile(r"\s+")
_EDGE_PUNCT = re.compile(r"^[\W_]+|[\W_]+$")
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-']*")
_STOP = frozenset(
    "a an the of and or in on for to with by from is are was were be which what who whom "
    "how does do did can could that this these those its it as at than then".split()
)


def data_dir() -> Path:
    return Path(os.environ.get("BIORAG_DATA", "data_local"))


def norm_text(s: str) -> str:
    """Lowercase, collapse whitespace, strip edge punctuation."""
    return _EDGE_PUNCT.sub("", _WS.sub(" ", s.strip().lower()))


# --------------------------------------------------------------------------- encoders / spans


class Encoder(Protocol):
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return L2-normalised float32 embeddings, shape (len(texts), d)."""


class SpanExtractor(Protocol):
    def spans(self, text: str) -> list[tuple[str, int, int]]:
        """Return (surface text used for linking, char start, char end)."""


class SapBertEncoder:
    """SapBERT [CLS] embeddings; fp16 on GPU when available."""

    def __init__(self, model_name: str = SAPBERT_MODEL, device: str | None = None,
                 batch_size: int = 256, max_length: int = 25):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        if self.device == "cuda":
            self.model = self.model.half()
        self.batch_size = batch_size
        self.max_length = max_length

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = []
        with self.torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                batch = self.tok(list(texts[i:i + self.batch_size]), padding=True, truncation=True,
                                 max_length=self.max_length, return_tensors="pt").to(self.device)
                cls = self.model(**batch).last_hidden_state[:, 0].float()
                cls = self.torch.nn.functional.normalize(cls, dim=-1)
                out.append(cls.cpu().numpy())
        if not out:
            return np.zeros((0, self.model.config.hidden_size), dtype=np.float32)
        return np.concatenate(out).astype(np.float32)


class ScispacySpans:
    """scispaCy NER spans; abbreviations are linked using their long form."""

    def __init__(self, model: str = SCISPACY_MODEL):
        import spacy

        self.nlp = spacy.load(model)
        try:
            from scispacy.abbreviation import AbbreviationDetector  # noqa: F401  (registers the pipe)

            self.nlp.add_pipe("abbreviation_detector")
            self.abbrev = True
        except Exception:  # scispacy missing or pipe unavailable: plain NER still works
            self.abbrev = False

    def spans(self, text: str) -> list[tuple[str, int, int]]:
        doc = self.nlp(text)
        long_forms = {}
        if self.abbrev:
            for ab in doc._.abbreviations:
                long_forms[(ab.start_char, ab.end_char)] = ab._.long_form.text
        return [(long_forms.get((e.start_char, e.end_char), e.text), e.start_char, e.end_char)
                for e in doc.ents]


# --------------------------------------------------------------------------- index


@dataclass
class ConceptIndex:
    names: list[str]          # normalised names, row-aligned with emb
    concept_ids: np.ndarray   # object array, row-aligned with emb
    emb: np.ndarray           # (N, d) float16/float32, L2-normalised
    exact: dict[str, str]     # normalised name -> concept_id
    preferred: dict[str, str] # concept_id -> preferred name

    def search(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Top-1 row index and cosine score for each query row."""
        q = q.astype(np.float32)
        best_idx = np.zeros(len(q), dtype=np.int64)
        best = np.full(len(q), -np.inf, dtype=np.float32)
        for start in range(0, len(self.emb), _SEARCH_CHUNK):
            block = self.emb[start:start + _SEARCH_CHUNK].astype(np.float32)
            scores = q @ block.T
            i = scores.argmax(axis=1)
            s = scores[np.arange(len(q)), i]
            better = s > best
            best[better] = s[better]
            best_idx[better] = i[better] + start
        return best_idx, best


def concept_names(concepts: pd.DataFrame, max_synonyms: int = 10) -> tuple[pd.DataFrame, dict[str, str]]:
    """Expand concepts.parquet into unique (name, concept_id) rows.

    A name shared by several concepts keeps the first concept whose *preferred* name it is,
    otherwise the first concept listing it.
    """
    rows: dict[str, tuple[str, int]] = {}  # name -> (concept_id, priority 0=preferred 1=synonym)
    preferred: dict[str, str] = {}
    for cid, pname, syns in zip(concepts["concept_id"], concepts["preferred_name"], concepts["synonyms"]):
        preferred[cid] = pname
        n = norm_text(pname)
        if n and (n not in rows or rows[n][1] > 0):
            rows[n] = (cid, 0)
        syn_list = list(syns) if syns is not None else []
        for s in syn_list[:max_synonyms]:
            n = norm_text(str(s))
            if n and n not in rows:
                rows[n] = (cid, 1)
    df = pd.DataFrame({"name": list(rows), "concept_id": [v[0] for v in rows.values()]})
    return df, preferred


def build_index(concepts_path: str | Path, encoder: Encoder, out_dir: str | Path | None = None,
                max_synonyms: int = 10) -> ConceptIndex:
    concepts = pd.read_parquet(concepts_path)
    names, preferred = concept_names(concepts, max_synonyms)
    emb = encoder.encode(names["name"].tolist()).astype(np.float16)
    idx = ConceptIndex(names["name"].tolist(), names["concept_id"].to_numpy(dtype=object), emb,
                       dict(zip(names["name"], names["concept_id"])), preferred)
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / INDEX_FILE, emb)
        names.to_parquet(out / NAMES_FILE, index=False)
        (out / META_FILE).write_text(json.dumps(_meta(concepts_path, max_synonyms)), encoding="utf-8")
    return idx


def _meta(concepts_path, max_synonyms) -> dict:
    p = Path(concepts_path)
    return {"concepts": str(p.resolve()), "mtime": p.stat().st_mtime, "size": p.stat().st_size,
            "max_synonyms": max_synonyms, "model": SAPBERT_MODEL}


def load_index(concepts_path: str | Path, out_dir: str | Path, max_synonyms: int = 10) -> ConceptIndex | None:
    """Load a cached index if it was built from the same concepts file; else None."""
    out = Path(out_dir)
    try:
        meta = json.loads((out / META_FILE).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if meta != _meta(concepts_path, max_synonyms):
        return None
    names = pd.read_parquet(out / NAMES_FILE)
    concepts = pd.read_parquet(concepts_path, columns=["concept_id", "preferred_name"])
    emb = np.load(out / INDEX_FILE, mmap_mode="r")
    return ConceptIndex(names["name"].tolist(), names["concept_id"].to_numpy(dtype=object), emb,
                        dict(zip(names["name"], names["concept_id"])),
                        dict(zip(concepts["concept_id"], concepts["preferred_name"])))


# --------------------------------------------------------------------------- linker


@dataclass
class _Cand:
    surface: str
    start: int
    end: int
    concept_id: str | None = None
    score: float = -1.0


class Linker:
    def __init__(self, index: ConceptIndex, encoder: Encoder, spans: SpanExtractor | None = None,
                 threshold: float = 0.7):
        self.index = index
        self.encoder = encoder
        self.span_extractor = spans
        self.threshold = threshold
        self._cache: dict[str, tuple[str, float]] = {}

    # -- candidates
    def _dictionary_spans(self, text: str) -> list[_Cand]:
        """Greedy longest exact match of dictionary names over word tokens."""
        toks = [(m.group(0), m.start(), m.end()) for m in _TOKEN.finditer(text)]
        out, i = [], 0
        while i < len(toks):
            for n in range(min(MAX_NGRAM, len(toks) - i), 0, -1):
                s, e = toks[i][1], toks[i + n - 1][2]
                key = norm_text(text[s:e])
                if n == 1 and key in _STOP:
                    continue
                if key in self.index.exact:
                    out.append(_Cand(text[s:e], s, e, self.index.exact[key], 1.0))
                    i += n
                    break
            else:
                i += 1
        return out

    def _score(self, cands: list[_Cand]) -> None:
        todo = [(c, norm_text(c.surface)) for c in cands if c.concept_id is None]
        todo = [(c, k) for c, k in todo if k and k not in _STOP]
        self._lookup([k for _, k in todo])
        for c, k in todo:
            c.concept_id, c.score = self._cache[k]

    def link(self, text: str) -> list[LinkedEntity]:
        cands = self._dictionary_spans(text)
        if self.span_extractor is not None:
            cands += [_Cand(s, a, b) for s, a, b in self.span_extractor.spans(text)]
        self._score(cands)
        kept = [c for c in cands if c.concept_id is not None and c.score >= self.threshold]
        # Overlaps: higher score wins, then longer span.
        kept.sort(key=lambda c: (-c.score, -(c.end - c.start), c.start))
        chosen: list[_Cand] = []
        for c in kept:
            if all(c.end <= o.start or c.start >= o.end for o in chosen):
                chosen.append(c)
        best: dict[str, _Cand] = {}
        for c in chosen:
            if c.concept_id not in best or c.score > best[c.concept_id].score:
                best[c.concept_id] = c
        return [LinkedEntity(text[c.start:c.end], c.start, c.end, c.concept_id, round(c.score, 4))
                for c in sorted(best.values(), key=lambda c: c.start)]

    def _lookup(self, keys: list[str]) -> None:
        """Fill the (concept_id, score) cache for normalised keys not seen yet."""
        if len(self._cache) > _CACHE_MAX:
            self._cache.clear()
        missing = sorted({k for k in keys if k not in self._cache})
        for k in [k for k in missing if k in self.index.exact]:
            self._cache[k] = (self.index.exact[k], 1.0)
        missing = [k for k in missing if k not in self._cache]
        if missing:
            idx, scores = self.index.search(self.encoder.encode(missing))
            for k, i, s in zip(missing, idx, scores):
                self._cache[k] = (self.index.concept_ids[i], float(s))

    def normalize(self, name: str) -> str | None:
        return self.normalize_many([name])[0]

    def normalize_many(self, names: Iterable[str]) -> list[str | None]:
        keys = [norm_text(str(n)) for n in names]
        self._lookup([k for k in keys if k])
        out = []
        for k in keys:
            cid, score = self._cache.get(k, (None, -1.0)) if k else (None, -1.0)
            out.append(cid if score >= self.threshold else None)
        return out

    def name(self, concept_id: str) -> str:
        return self.index.preferred.get(concept_id, concept_id)


# --------------------------------------------------------------------------- module-level API

_LINKER: Linker | None = None


def get_linker(cfg=None) -> Linker:
    """Process-wide linker built from $BIORAG_DATA/concepts.parquet (index cached on disk)."""
    global _LINKER
    if _LINKER is None:
        threshold = float(cfg.forward.link_threshold) if cfg is not None else 0.7
        concepts = data_dir() / "concepts.parquet"
        encoder = SapBertEncoder()
        index = load_index(concepts, data_dir()) or build_index(concepts, encoder, data_dir())
        _LINKER = Linker(index, encoder, ScispacySpans(), threshold)
    elif cfg is not None:
        _LINKER.threshold = float(cfg.forward.link_threshold)
    return _LINKER


def set_linker(linker: Linker | None) -> None:
    """Install a linker (tests, notebooks). None resets to lazy default."""
    global _LINKER
    _LINKER = linker


def link(text: str) -> list[LinkedEntity]:
    return get_linker().link(text)


def normalize(name: str) -> str | None:
    return get_linker().normalize(name)


def normalize_many(names: Iterable[str]) -> list[str | None]:
    return get_linker().normalize_many(names)
