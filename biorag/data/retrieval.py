"""Search over the corpus (spec Person 1 items 6-7).

    bm25_search(text, k)    -> list[Hit]   bm25s index in $BIORAG_DATA/bm25/, source="bm25"
    dense_search(text, k)   -> list[Hit]   MedCPT Query encoder vs. dense.npy, source="dense"
    encode_query(text)      -> np.ndarray  MedCPT Query embedding (768,), float32
    doc_embeddings(doc_ids) -> np.ndarray  MedCPT Article embeddings, zero rows for unknown IDs

Indexes load once per process (and again if $BIORAG_DATA changes). Hits are sorted best
first and carry corpus doc IDs ("PMID:<n>" or "PMC<n>#p<i>").
Build the indexes with `python -m biorag.data.build_bm25` and `python -m biorag.data.build_dense`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from biorag.common.paths import data_dir
from biorag.common.schema import Hit

QUERY_MODEL = "ncbi/MedCPT-Query-Encoder"
QUERY_MAX_TOKENS = 64
BM25_DIR = "bm25"
DOC_IDS_FILE = "doc_ids.json"
DENSE_FILE = "dense.npy"
DENSE_IDS_FILE = "dense_ids.json"

_state: dict = {}
_encoder: Callable[[str], np.ndarray] | None = None


def _cached(name: str, build):
    """Per-$BIORAG_DATA cache so tests can switch data directories."""
    key = (name, str(Path(data_dir()).resolve()))
    if key not in _state:
        _state[key] = build()
    return _state[key]


def reset() -> None:
    _state.clear()


def tokenize(texts: list[str]):
    """Tokenizer shared by the index builder and the search (they must match)."""
    import bm25s

    return bm25s.tokenize(texts, stopwords="en", show_progress=False)


# --------------------------------------------------------------------------- BM25


def _bm25():
    def build():
        import bm25s

        d = Path(data_dir()) / BM25_DIR
        model = bm25s.BM25.load(str(d))
        ids = json.loads((d / DOC_IDS_FILE).read_text(encoding="utf-8"))
        return model, ids
    return _cached("bm25", build)


def bm25_search(text: str, k: int) -> list[Hit]:
    model, ids = _bm25()
    k = min(int(k), len(ids))
    if k <= 0 or not text.strip():
        return []
    rows, scores = model.retrieve(tokenize([text]), k=k, show_progress=False)
    return [Hit(ids[int(i)], float(s), "bm25") for i, s in zip(rows[0], scores[0])]


# --------------------------------------------------------------------------- dense


def _dense():
    def build():
        d = Path(data_dir())
        emb = np.load(d / DENSE_FILE).astype(np.float32, copy=False)
        ids = json.loads((d / DENSE_IDS_FILE).read_text(encoding="utf-8"))
        if len(ids) != emb.shape[0]:
            raise ValueError(f"{DENSE_FILE} has {emb.shape[0]} rows but {DENSE_IDS_FILE} lists {len(ids)} IDs")
        return emb, ids, {doc_id: i for i, doc_id in enumerate(ids)}
    return _cached("dense", build)


def set_query_encoder(fn: Callable[[str], np.ndarray] | None) -> None:
    """Replace the MedCPT query encoder (tests); None restores it."""
    global _encoder
    _encoder = fn


def _medcpt_encoder():
    def build():
        import torch
        from transformers import AutoModel, AutoTokenizer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(QUERY_MODEL)
        model = AutoModel.from_pretrained(QUERY_MODEL).to(device).eval()

        def encode(text: str) -> np.ndarray:
            with torch.no_grad():
                enc = tok([text], truncation=True, padding=True, max_length=QUERY_MAX_TOKENS,
                          return_tensors="pt").to(device)
                return model(**enc).last_hidden_state[:, 0, :].float().cpu().numpy()[0]
        return encode
    key = ("medcpt_query",)
    if key not in _state:
        _state[key] = build()
    return _state[key]


def encode_query(text: str) -> np.ndarray:
    fn = _encoder or _medcpt_encoder()
    return np.asarray(fn(text), dtype=np.float32).reshape(-1)


def dense_search(text: str, k: int) -> list[Hit]:
    emb, ids, _ = _dense()
    k = min(int(k), len(ids))
    if k <= 0:
        return []
    scores = emb @ encode_query(text)  # MedCPT is trained for inner product
    top = np.argpartition(-scores, k - 1)[:k] if k < len(ids) else np.arange(len(ids))
    top = top[np.lexsort((top, -scores[top]))]
    return [Hit(ids[int(i)], float(scores[i]), "dense") for i in top]


def doc_embeddings(doc_ids: Sequence[str]) -> np.ndarray:
    emb, _, row = _dense()
    out = np.zeros((len(doc_ids), emb.shape[1]), dtype=np.float32)
    for j, doc_id in enumerate(doc_ids):
        i = row.get(doc_id)
        if i is not None:
            out[j] = emb[i]
    return out
