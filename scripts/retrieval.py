#!/usr/bin/env python3
"""Shared retrieval over the corpus: BM25, dense (MedCPT), or hybrid (Reciprocal Rank Fusion).

Python use (from the project root; in Colab first run sys.path.append('scripts')):
    from retrieval import Retriever
    r = Retriever()                                  # default paths under data/
    r.retrieve("metformin lactic acidosis", k=10)    # hybrid: [(pmid, score), ...]
    r.retrieve("...", k=10, mode="bm25")             # or "dense"
    r.get_doc("28417525")                            # full record (title, abstract, text, ...)

Command line:
    python scripts/retrieval.py "metformin lactic acidosis" --k 5 --mode hybrid

Notes:
  - Documents are identified by PMID everywhere.
  - Scores are NOT comparable across modes: BM25 = BM25 score, dense = inner product,
    hybrid = RRF score. Rank order is what matters.
  - Dense mode encodes the query with ncbi/MedCPT-Query-Encoder (downloaded on first use, ~440 MB).
    The corpus side was embedded with MedCPT-Article-Encoder (scripts/embed_corpus.py).
"""
import argparse
import json
import os

import bm25s
import numpy as np

QUERY_MODEL = "ncbi/MedCPT-Query-Encoder"


class Retriever:
    def __init__(self, bm25_dir="data/index/bm25", medcpt_dir="data/index/medcpt",
                 corpus="data/corpus/corpus.jsonl", device=None):
        self.corpus_path = corpus
        self.bm25 = bm25s.BM25.load(bm25_dir)
        self.pmids = json.load(open(os.path.join(bm25_dir, "pmids.json")))
        dense_pmids = json.load(open(os.path.join(medcpt_dir, "pmids.json")))
        assert dense_pmids == self.pmids, "BM25 and MedCPT indexes were built from different corpora/orderings"
        self.emb = np.load(os.path.join(medcpt_dir, "embeddings.npy"))
        assert self.emb.shape[0] == len(self.pmids)
        self.device = device
        self._tok = self._model = None
        self._offsets = None

    # ---- retrieval ----
    def _bm25(self, query, k):
        toks = bm25s.tokenize([query], stopwords="en", show_progress=False)
        ids, scores = self.bm25.retrieve(toks, k=k, show_progress=False)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0])]

    def _load_query_encoder(self):
        import torch
        from transformers import AutoModel, AutoTokenizer
        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self._tok = AutoTokenizer.from_pretrained(QUERY_MODEL)
        self._model = AutoModel.from_pretrained(QUERY_MODEL).to(self.device).eval()

    def encode_query(self, query):
        """MedCPT query embedding (768,) float32, comparable by inner product with the corpus embeddings."""
        import torch
        if self._model is None:
            self._load_query_encoder()
        with torch.no_grad():
            enc = self._tok([query], truncation=True, padding=True, return_tensors="pt", max_length=64).to(self.device)
            return self._model(**enc).last_hidden_state[:, 0, :].float().cpu().numpy()[0]

    def _dense(self, query, k):
        scores = self.emb @ self.encode_query(query)
        top = np.argpartition(-scores, k)[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top]

    def retrieve(self, query, k=10, mode="hybrid", pool=100, rrf_k=60):
        """Return the top-k [(pmid, score)] for a query. mode: 'bm25' | 'dense' | 'hybrid' (RRF)."""
        if mode == "bm25":
            res = self._bm25(query, k)
        elif mode == "dense":
            res = self._dense(query, k)
        elif mode == "hybrid":
            fused = {}
            for ranked in (self._bm25(query, pool), self._dense(query, pool)):
                for rank, (i, _) in enumerate(ranked):
                    fused[i] = fused.get(i, 0.0) + 1.0 / (rrf_k + rank + 1)
            res = sorted(fused.items(), key=lambda x: -x[1])[:k]
        else:
            raise ValueError("mode must be 'bm25', 'dense' or 'hybrid'")
        return [(self.pmids[i], s) for i, s in res]

    # ---- document lookup ----
    def get_doc(self, pmid):
        """Return the full corpus record for a PMID (builds a byte-offset index on first call, a few seconds)."""
        if self._offsets is None:
            self._offsets, pos = {}, 0
            with open(self.corpus_path, "rb") as f:
                for line in f:
                    self._offsets[self.pmids[len(self._offsets)]] = pos
                    pos += len(line)
        with open(self.corpus_path, "rb") as f:
            f.seek(self._offsets[str(pmid)])
            return json.loads(f.readline())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--mode", default="hybrid", choices=["bm25", "dense", "hybrid"])
    a = ap.parse_args()
    r = Retriever()
    for pmid, s in r.retrieve(a.query, k=a.k, mode=a.mode):
        d = r.get_doc(pmid)
        print(f"{pmid}\t{s:.3f}\t{d['year']}\t{d['title'][:90]}")
