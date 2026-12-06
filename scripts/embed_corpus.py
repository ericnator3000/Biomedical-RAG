#!/usr/bin/env python3
"""Embed the corpus with MedCPT-Article-Encoder, in resumable chunks.

Each document is encoded as (title, abstract), max 512 tokens, using the [CLS] vector.
Chunks are saved as <out>/chunk_00000.npy ... plus pmids.json (row order). Re-running skips
finished chunks, so a crash or a Colab disconnect loses at most one chunk.

Works on CUDA (Colab T4), Apple MPS (Mac), or CPU. Queries must be embedded with the
separate MedCPT-Query-Encoder (ncbi/MedCPT-Query-Encoder) at retrieval time.

Usage:
  python embed_corpus.py --corpus data/corpus/corpus.jsonl --out data/index/medcpt
  python embed_corpus.py --corpus data/corpus/corpus.jsonl --out data/index/medcpt_test --limit 64
  python embed_corpus.py ... --merge     # combine chunks into embeddings.npy at the end
"""
import argparse
import json
import os

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MODEL = "ncbi/MedCPT-Article-Encoder"


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--chunk-size", type=int, default=5000)
    ap.add_argument("--limit", type=int, default=None, help="only the first N docs (for testing)")
    ap.add_argument("--merge", action="store_true", help="merge chunks into embeddings.npy when done")
    a = ap.parse_args()

    pmids, titles, abstracts = [], [], []
    for line in open(a.corpus):
        d = json.loads(line)
        pmids.append(d["pmid"]); titles.append(d["title"]); abstracts.append(d["abstract"])
        if a.limit and len(pmids) >= a.limit:
            break
    os.makedirs(a.out, exist_ok=True)
    json.dump(pmids, open(os.path.join(a.out, "pmids.json"), "w"))

    device = pick_device()
    print(f"{len(pmids)} docs, device={device}")
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).to(device).eval()
    if device == "cuda":
        model.half()

    n_chunks = (len(pmids) + a.chunk_size - 1) // a.chunk_size
    for c in range(n_chunks):
        path = os.path.join(a.out, f"chunk_{c:05d}.npy")
        if os.path.exists(path):
            continue
        lo, hi = c * a.chunk_size, min((c + 1) * a.chunk_size, len(pmids))
        vecs = []
        with torch.no_grad():
            for i in range(lo, hi, a.batch_size):
                j = min(i + a.batch_size, hi)
                enc = tok(titles[i:j], abstracts[i:j], truncation=True, padding=True,
                          return_tensors="pt", max_length=512).to(device)
                out = model(**enc).last_hidden_state[:, 0, :]
                vecs.append(out.float().cpu().numpy())
        np.save(path + ".tmp.npy", np.concatenate(vecs))
        os.rename(path + ".tmp.npy", path)
        print(f"chunk {c + 1}/{n_chunks} saved ({hi}/{len(pmids)})", flush=True)

    if a.merge:
        arr = np.concatenate([np.load(os.path.join(a.out, f"chunk_{c:05d}.npy")) for c in range(n_chunks)])
        np.save(os.path.join(a.out, "embeddings.npy"), arr)
        print(f"merged: {arr.shape}")


if __name__ == "__main__":
    main()
