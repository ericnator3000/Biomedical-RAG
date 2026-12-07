"""Build the BM25 index (spec Person 1 item 6) over corpus.parquet.

Indexes "title + text" of every row and writes $BIORAG_DATA/bm25/ (bm25s files) plus
bm25/doc_ids.json (index row -> doc_id), which biorag.data.retrieval.bm25_search loads.

    python -m biorag.data.build_bm25 [--corpus PATH] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from biorag.common.paths import data_dir
from biorag.data.retrieval import BM25_DIR, DOC_IDS_FILE, tokenize


def build(corpus_path: Path, out_dir: Path) -> int:
    import bm25s
    import pyarrow.parquet as pq

    t = pq.read_table(corpus_path, columns=["doc_id", "title", "text"])
    ids = t.column("doc_id").to_pylist()
    texts = [f"{a or ''} {b or ''}".strip() for a, b in zip(t.column("title").to_pylist(), t.column("text").to_pylist())]
    del t
    model = bm25s.BM25()
    model.index(tokenize(texts), show_progress=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(out_dir))
    (out_dir / DOC_IDS_FILE).write_text(json.dumps(ids), encoding="utf-8")
    return len(ids)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default=str(data_dir() / "corpus.parquet"))
    ap.add_argument("--out", default=str(data_dir() / BM25_DIR))
    a = ap.parse_args(argv)
    n = build(Path(a.corpus), Path(a.out))
    print(f"indexed {n} docs -> {a.out}")


if __name__ == "__main__":
    main()
