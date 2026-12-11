"""Build dense.npy + dense_ids.json: MedCPT Article-Encoder embeddings, row order = dense_ids.json.

Embeds [title, text] per corpus row (max 512 tokens, CLS vector). Use --reuse to copy vectors from an
earlier embedding run (embeddings.npy + pmids.json keyed by bare PMID) for "PMID:<n>" rows, so only
rows without a vector (the PMC chunks) are encoded. Use --base DIR to copy vectors from DIR/dense.npy +
DIR/dense_ids.json for every row already embedded there (appending new papers to a built corpus). Runs on cuda / xpu (Intel; both fp16) / mps / cpu; ~25 min on a Colab T4.
Resumable: encoded chunks are saved under <out>/dense_parts/ and skipped on re-run.

Usage: python -m biorag.data.build_dense [--corpus ...] [--out $BIORAG_DATA] [--reuse DIR_WITH_embeddings.npy+pmids.json]
       python -m biorag.data.build_dense --corpus data_recent/corpus.parquet --out data_recent --base data_local
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from biorag.common.paths import data_dir

MODEL = "ncbi/MedCPT-Article-Encoder"


def encode_rows(titles, texts, batch_size=64, device=None):
    import torch
    from transformers import AutoModel, AutoTokenizer
    device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available()
                        else "xpu" if torch.xpu.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).to(device).eval()
    if device in ("cuda", "xpu"):
        model = model.half()
    out = []
    order = np.argsort([len(t) for t in texts])  # length-sort to cut padding
    with torch.no_grad():
        for i in range(0, len(order), batch_size):
            b = order[i:i + batch_size]
            enc = tok([titles[j] for j in b], [texts[j] for j in b], truncation=True, padding=True,
                      max_length=512, return_tensors="pt").to(device)
            out.append(model(**enc).last_hidden_state[:, 0, :].float().cpu().numpy())
    emb = np.concatenate(out) if out else np.zeros((0, 768), np.float32)
    res = np.zeros_like(emb)
    res[order] = emb
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default=str(data_dir() / "corpus.parquet"))
    ap.add_argument("--out", default=str(data_dir()))
    ap.add_argument("--reuse")
    ap.add_argument("--base", help="dir with dense.npy + dense_ids.json to copy matching rows from")
    ap.add_argument("--chunk-size", type=int, default=5000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--limit", type=int, help="only the first N rows needing encoding (smoke test)")
    a = ap.parse_args()

    df = pd.read_parquet(a.corpus)
    ids = list(df.doc_id)
    emb = np.zeros((len(df), 768), np.float32)
    have = np.zeros(len(df), bool)
    if a.reuse:
        old = np.load(os.path.join(a.reuse, "embeddings.npy"))
        row = {"PMID:" + p: i for i, p in enumerate(json.load(open(os.path.join(a.reuse, "pmids.json"))))}
        for j, d in enumerate(ids):
            i = row.get(d)
            if i is not None:
                emb[j], have[j] = old[i], True
        print(f"reused {have.sum()} vectors")
    if a.base:
        old = np.load(os.path.join(a.base, "dense.npy"), mmap_mode="r")
        row = {d: i for i, d in enumerate(json.load(open(os.path.join(a.base, "dense_ids.json"))))}
        pairs = [(j, row[d]) for j, d in enumerate(ids) if d in row and not have[j]]
        if pairs:
            js, isrc = map(np.array, zip(*pairs))
            emb[js] = old[isrc]
            have[js] = True
        print(f"copied {len(pairs)} vectors from {a.base}")
    todo = np.flatnonzero(~have)
    if a.limit:
        todo = todo[:a.limit]
    parts = os.path.join(a.out, "dense_parts")
    os.makedirs(parts, exist_ok=True)
    for c, s in enumerate(range(0, len(todo), a.chunk_size)):
        p = os.path.join(parts, f"part_{c:05d}.npy")
        sel = todo[s:s + a.chunk_size]
        if not os.path.exists(p):
            np.save(p, encode_rows(list(df.title.iloc[sel]), list(df.text.iloc[sel]), a.batch_size))
            print(f"encoded chunk {c} ({len(sel)} rows)", flush=True)
        emb[sel] = np.load(p)
        have[sel] = True
    if not have.all() and not a.limit:
        raise SystemExit("rows without vectors remain")
    assert np.isfinite(emb).all()
    if a.limit:
        print("limit set: not writing dense.npy"); return
    np.save(os.path.join(a.out, "dense.npy"), emb)
    json.dump(ids, open(os.path.join(a.out, "dense_ids.json"), "w"))
    print(f"wrote dense.npy {emb.shape}")


if __name__ == "__main__":
    main()
