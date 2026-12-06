#!/usr/bin/env python3
"""Build a BM25S keyword index over the corpus and (optionally) run a test query.

Indexes each document's `text` field (title + abstract, plus body for PMC articles).
Saves the index plus `pmids.json` (row order -> PMID) so retrieval results map back to PMIDs.

Usage:
  python build_bm25.py --corpus data/corpus/corpus.jsonl --out data/index/bm25
  python build_bm25.py --out data/index/bm25 --query "metformin lactic acidosis" --k 5

Load in code:
  import bm25s, json
  r = bm25s.BM25.load("data/index/bm25"); pmids = json.load(open("data/index/bm25/pmids.json"))
  ids, scores = r.retrieve(bm25s.tokenize(["query"], stopwords="en"), k=10)   # pmids[ids[0][j]]
"""
import argparse
import json
import os

import bm25s


def search(out, query, k):
    r = bm25s.BM25.load(out)
    pmids = json.load(open(os.path.join(out, "pmids.json")))
    ids, scores = r.retrieve(bm25s.tokenize([query], stopwords="en", show_progress=False), k=k, show_progress=False)
    for i, s in zip(ids[0], scores[0]):
        print(f"{pmids[i]}\t{s:.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus")
    ap.add_argument("--out", required=True)
    ap.add_argument("--query")
    ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args()

    if a.corpus:
        pmids, texts = [], []
        for line in open(a.corpus):
            d = json.loads(line)
            pmids.append(d["pmid"])
            texts.append(d["text"])
        print(f"indexing {len(texts)} documents")
        tokens = bm25s.tokenize(texts, stopwords="en")
        retriever = bm25s.BM25()
        retriever.index(tokens)
        os.makedirs(a.out, exist_ok=True)
        retriever.save(a.out)
        json.dump(pmids, open(os.path.join(a.out, "pmids.json"), "w"))
        print(f"saved to {a.out}")
    if a.query:
        search(a.out, a.query, a.k)


if __name__ == "__main__":
    main()
