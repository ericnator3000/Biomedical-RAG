"""Stand-ins for modules other people own, coded to the spec's interfaces.

Delete each fake once the real module lands:
    FakeKGStore   -> biorag.kg.store.KGStore          (Person 3)
    FakeBackend   -> biorag.data.retrieval / corpus   (Person 1)
    TrigramEncoder / RegexSpans -> real SapBERT / scispaCy (tests marked `models` use those)
"""
from __future__ import annotations

import re
import zlib
from collections import defaultdict

import networkx as nx
import numpy as np

from biorag.common.schema import Doc, Hit, Path, Triple

# ----------------------------------------------------------------------------- fixture data

CONCEPTS = [
    # concept_id, preferred_name, synonyms, semantic_type
    ("UMLS:C0011849", "diabetes mellitus", ["diabetes", "DM"], "Disease or Syndrome"),
    ("UMLS:C0011860", "type 2 diabetes mellitus", ["type 2 diabetes", "T2DM", "NIDDM"], "Disease or Syndrome"),
    ("UMLS:C0025598", "metformin", ["metformin hydrochloride", "glucophage"], "Pharmacologic Substance"),
    ("UMLS:C0011881", "diabetic nephropathy", ["diabetic kidney disease"], "Disease or Syndrome"),
    ("UMLS:C0022660", "acute kidney injury", ["acute renal failure", "AKI"], "Disease or Syndrome"),
    ("UMLS:C0003211", "nonsteroidal anti-inflammatory drug", ["NSAID", "NSAIDs"], "Pharmacologic Substance"),
    ("UMLS:C0020740", "ibuprofen", ["advil"], "Pharmacologic Substance"),
    ("UMLS:C0003015", "angiotensin-converting enzyme inhibitor", ["ACE inhibitor"], "Pharmacologic Substance"),
    ("UMLS:C0065374", "lisinopril", [], "Pharmacologic Substance"),
    ("UMLS:C0020538", "hypertension", ["high blood pressure"], "Disease or Syndrome"),
    ("UMLS:C0001128", "lactic acidosis", [], "Disease or Syndrome"),
    ("UMLS:C0020615", "hypoglycemia", ["low blood sugar"], "Disease or Syndrome"),
    ("UMLS:C0021655", "insulin resistance", [], "Pathologic Function"),
    ("UMLS:C0021641", "insulin", [], "Pharmacologic Substance"),
    ("UMLS:C0011847", "diabetes insipidus", [], "Disease or Syndrome"),
]

TRIPLES = [
    # head, relation, tail, layer, doc_ids
    ("UMLS:C0025598", "indication", "UMLS:C0011860", "trusted", []),
    ("UMLS:C0011860", "complication", "UMLS:C0011881", "trusted", []),
    ("UMLS:C0065374", "indication", "UMLS:C0011881", "learned", ["PMID:3", "PMID:4"]),
    ("UMLS:C0065374", "indication", "UMLS:C0020538", "trusted", []),
    ("UMLS:C0025598", "side_effect", "UMLS:C0001128", "learned", ["PMID:2"]),
    ("UMLS:C0020740", "side_effect", "UMLS:C0022660", "learned", ["PMID:5", "PMID:6"]),
    ("UMLS:C0003211", "side_effect", "UMLS:C0022660", "trusted", ["PMID:6"]),
    ("UMLS:C0021641", "indication", "UMLS:C0011860", "trusted", []),
    ("UMLS:C0011860", "associated_with", "UMLS:C0021655", "trusted", []),
    ("UMLS:C0021641", "side_effect", "UMLS:C0020615", "trusted", ["PMID:7"]),
]

DOCS = [
    ("PMID:1", "Metformin as first-line therapy", "Metformin remains first-line therapy for type 2 diabetes mellitus and lowers hepatic glucose output."),
    ("PMID:2", "Metformin-associated lactic acidosis", "Lactic acidosis is a rare but serious adverse effect of metformin in patients with renal impairment."),
    ("PMID:3", "ACE inhibitors in diabetic nephropathy", "Lisinopril slows progression of diabetic nephropathy and reduces albuminuria in type 2 diabetes."),
    ("PMID:4", "Renin-angiotensin blockade", "Angiotensin-converting enzyme inhibitors such as lisinopril protect the kidney in diabetic kidney disease."),
    ("PMID:5", "Ibuprofen and the kidney", "Ibuprofen use is associated with acute kidney injury, particularly in dehydrated patients."),
    ("PMC9000001#p0", "NSAID-induced kidney damage: review", "Nonsteroidal anti-inflammatory drugs reduce renal prostaglandins and can precipitate acute kidney injury."),
    ("PMID:6", "NSAIDs and acute renal failure", "NSAIDs including ibuprofen increase the risk of acute renal failure in older adults."),
    ("PMID:7", "Insulin and hypoglycemia", "Hypoglycemia is the most common adverse event of insulin therapy."),
    ("PMID:8", "Hypertension guidelines", "Lisinopril is widely used to treat hypertension and heart failure."),
    ("PMID:9", "Insulin resistance", "Insulin resistance precedes type 2 diabetes and is worsened by obesity."),
    ("PMID:10", "Diabetes insipidus", "Diabetes insipidus is unrelated to glucose metabolism and causes polyuria."),
    ("PMID:11", "Exercise and glucose", "Regular exercise improves glycemic control in type 2 diabetes."),
    ("PMID:12", "Statins in diabetes", "Statin therapy reduces cardiovascular events in patients with diabetes."),
    ("PMID:13", "SGLT2 inhibitors", "SGLT2 inhibitors slow diabetic kidney disease progression."),
    ("PMID:14", "Aspirin", "Low-dose aspirin is used for cardiovascular prevention."),
    ("PMID:15", "Contrast nephropathy", "Iodinated contrast can cause acute kidney injury in diabetic patients."),
    ("PMID:16", "Metformin and B12", "Long-term metformin use lowers vitamin B12 levels."),
    ("PMID:17", "Gout", "Gout flares are treated with NSAIDs or colchicine."),
    ("PMID:18", "Asthma", "Inhaled corticosteroids are the mainstay of asthma control."),
    ("PMID:19", "Migraine", "Ibuprofen is effective for acute migraine attacks."),
]

_WORD = re.compile(r"[a-z0-9]+")


def _hash_vec(features, dim):
    v = np.zeros(dim, dtype=np.float32)
    for f in features:
        v[zlib.crc32(f.encode()) % dim] += 1.0  # stable across processes, unlike hash()
    n = np.linalg.norm(v)
    return v / n if n else v


# ----------------------------------------------------------------------------- linker fakes


class TrigramEncoder:
    """Character-trigram hashing embedding: near-identical strings score close to 1."""

    def __init__(self, dim=512):
        self.dim = dim
        self.calls = 0

    def encode(self, texts):
        self.calls += 1
        out = []
        for t in texts:
            s = f"  {t.lower()} "
            out.append(_hash_vec([s[i:i + 3] for i in range(len(s) - 2)], self.dim))
        return np.stack(out) if out else np.zeros((0, self.dim), dtype=np.float32)


class RegexSpans:
    """Stand-in for scispaCy: every run of 1-3 non-stopwords ending in a noun-ish word."""

    STOP = set("which what is of by the a an and or for with in to does do treated treat "
               "complication complications drug drugs cause causes".split())

    def spans(self, text):
        out = []
        for m in re.finditer(r"[A-Za-z][A-Za-z0-9\-]+", text):
            if m.group(0).lower() not in self.STOP:
                out.append((m.group(0), m.start(), m.end()))
        return out


# ----------------------------------------------------------------------------- KG fake


class FakeKGStore:
    """In-memory KGStore with the spec'd read API (neighbors, docs_for, to_networkx, name, ...)."""

    def __init__(self, triples, names):
        self.triples = {t.key: t for t in triples}
        self.names = names
        self._out = defaultdict(list)
        for t in self.triples.values():
            self._out[t.head].append(t)
            self._out[t.tail].append(t)

    @classmethod
    def fixture(cls):
        ts = [Triple(h, r, t, doc_ids=list(d), confidence=1.0 if layer == "trusted" else 0.6, layer=layer,
                     source="primekg" if layer == "trusted" else "llm") for h, r, t, layer, d in TRIPLES]
        return cls(ts, {c[0]: c[1] for c in CONCEPTS})

    def _edges(self, node, layers):
        return [t for t in self._out.get(node, []) if t.layer in layers]

    def neighbors(self, concept_ids, hops, layers):
        paths = []
        for c in concept_ids:
            for t1 in self._edges(c, layers):
                paths.append(Path([t1]))
                if hops >= 2:
                    mid = t1.tail if t1.head == c else t1.head
                    for t2 in self._edges(mid, layers):
                        if t2.key != t1.key:
                            paths.append(Path([t1, t2]))
        return paths

    def docs_for(self, t):
        return list(self.triples[t.key].doc_ids) if t.key in self.triples else []

    def has_edge(self, head, relation, tail, layers):
        t = self.triples.get((head, relation, tail))
        return t if t is not None and t.layer in layers else None

    def to_networkx(self, layers):
        g = nx.MultiDiGraph()
        for t in self.triples.values():
            if t.layer in layers:
                g.add_edge(t.head, t.tail, triple=t)
        return g

    def size(self):
        n = defaultdict(int)
        for t in self.triples.values():
            n[t.layer] += 1
        return {"trusted": n["trusted"], "learned": n["learned"]}

    def name(self, concept_id):
        return self.names.get(concept_id, concept_id)


# ----------------------------------------------------------------------------- data fake


class FakeBackend:
    """BM25 (bm25s) + hashed bag-of-words 'dense' search over the 20 fixture docs."""

    def __init__(self, dim=256):
        import bm25s

        self.docs = {d: Doc(d, t, x) for d, t, x in DOCS}
        self.ids = [d[0] for d in DOCS]
        self.dim = dim
        corpus_text = [f"{t} {x}" for _, t, x in DOCS]
        self.bm25 = bm25s.BM25()
        self.bm25.index(bm25s.tokenize(corpus_text, stopwords="en", show_progress=False), show_progress=False)
        self.emb = np.stack([self._embed(s) for s in corpus_text])
        self.calls = defaultdict(int)

    def _embed(self, text):
        return _hash_vec(_WORD.findall(text.lower()), self.dim)

    def bm25_search(self, text, k):
        self.calls["bm25"] += 1
        k = min(k, len(self.ids))
        res, scores = self.bm25.retrieve(bm25s_tokenize(text), k=k, show_progress=False)
        return [Hit(self.ids[i], float(s), "bm25") for i, s in zip(res[0], scores[0])]

    def dense_search(self, text, k):
        self.calls["dense"] += 1
        s = self.emb @ self._embed(text)
        order = np.argsort(-s, kind="stable")[:k]
        return [Hit(self.ids[i], float(s[i]), "dense") for i in order]

    def encode_query(self, text):
        return self._embed(text)

    def get_doc(self, doc_id):
        return self.docs.get(doc_id)

    def doc_embeddings(self, doc_ids):
        row = {d: i for i, d in enumerate(self.ids)}
        return np.stack([self.emb[row[d]] if d in row else np.zeros(self.dim, np.float32) for d in doc_ids])


def bm25s_tokenize(text):
    import bm25s

    return bm25s.tokenize([text], stopwords="en", show_progress=False)
