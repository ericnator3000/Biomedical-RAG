"""Second data directory with post-cutoff papers added: data_recent/ (post-cutoff benchmark, step 3).

    python -m biorag.data.fetch_corpus --queries scripts/queries_recent.tsv --out data_local/raw/recent.jsonl \\
        --min-edat 2026/06/01
    python -m biorag.data.add_recent [--jsonl data_local/raw/recent.jsonl] [--base data_local] [--out data_recent]
    python -m biorag.data.build_dense --corpus data_recent/corpus.parquet --out data_recent --base data_local

Writes <out>/corpus.parquet (the base corpus plus every fetched PubMed abstract whose Entrez date is on or
after --min-edat and which the base corpus lacks; reviews, guidelines and meta-analyses are skipped since they
restate earlier findings), <out>/recent_docs.json ({doc_id: edat}) and <out>/bm25/.
Static files (concepts, relations, seed KG, SapBERT index) are hard-linked from the base directory, so they
take no extra disk. The base directory is never modified, so runs on it are unaffected.

Use it by pointing the pipeline at it and sharing the base directory's LLM cache and spend total:
    BIORAG_DATA=data_recent BIORAG_SHARED=data_local python -m biorag.pipeline.run configs/recent_*.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

LINKED = ["concepts.parquet", "relations.json", "seed_kg.parquet",
          "sapbert_index.npy", "sapbert_names.parquet"]
MIN_EDAT = "2026-06-01"  # two weeks after the answer model's pre-training cutoff (2026-05-18)
SECONDARY = {"Review", "Systematic Review", "Meta-Analysis", "Guideline", "Practice Guideline", "Editorial",
             "Comment", "Letter", "Consensus Development Conference", "Scoping Review"}


def recent_rows(jsonl: Path, min_edat: str, known: set[str]) -> list[dict]:
    """Corpus rows for fetched PubMed abstracts entered on/after min_edat and absent from `known`."""
    rows, seen = [], set()
    with open(jsonl, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            doc_id = f"PMID:{d['pmid']}"
            edat = d.get("edat") or ""
            if d.get("source") != "pubmed" or edat < min_edat or doc_id in known or doc_id in seen \
                    or SECONDARY & set(d.get("pub_types") or ()):
                continue
            seen.add(doc_id)
            year = str(d.get("year") or "")[:4]
            rows.append({"doc_id": doc_id, "title": d.get("title") or "", "text": d["text"],
                         "year": int(year) if year.isdigit() else int(edat[:4]), "edat": edat})
    return rows


def link(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main(argv=None) -> None:
    import pandas as pd

    from biorag.data.build_bm25 import build as build_bm25
    from biorag.data.retrieval import BM25_DIR

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jsonl", default="data_local/raw/recent.jsonl")
    ap.add_argument("--base", default="data_local")
    ap.add_argument("--out", default="data_recent")
    ap.add_argument("--min-edat", default=MIN_EDAT, help="YYYY-MM-DD")
    a = ap.parse_args(argv)
    base, out = Path(a.base), Path(a.out)
    if base.resolve() == out.resolve():
        raise SystemExit("--out must differ from --base")
    out.mkdir(parents=True, exist_ok=True)

    corpus = pd.read_parquet(base / "corpus.parquet")
    rows = recent_rows(Path(a.jsonl), a.min_edat, set(corpus.doc_id))
    if not rows:
        raise SystemExit(f"no documents in {a.jsonl} with edat >= {a.min_edat}")
    new = pd.DataFrame(rows)
    merged = pd.concat([corpus, new[corpus.columns]], ignore_index=True)
    merged.to_parquet(out / "corpus.parquet", index=False)
    (out / "recent_docs.json").write_text(json.dumps(dict(zip(new.doc_id, new.edat)), indent=0), encoding="utf-8")
    print(f"corpus: {len(corpus)} base + {len(new)} recent (edat {new.edat.min()} .. {new.edat.max()})")

    for name in LINKED:
        if (base / name).exists():
            link(base / name, out / name)
    meta = base / "sapbert_meta.json"
    if meta.exists():  # the SapBERT index is keyed by the concepts file's path; re-key it for <out>
        from biorag.forward.linker import META_FILE, _meta

        m = json.loads(meta.read_text(encoding="utf-8"))
        if m == _meta(base / "concepts.parquet", m["max_synonyms"]):
            (out / META_FILE).write_text(json.dumps(_meta(out / "concepts.parquet", m["max_synonyms"])),
                                         encoding="utf-8")
    n = build_bm25(out / "corpus.parquet", out / BM25_DIR)
    print(f"bm25: {n} docs -> {out / BM25_DIR}")
    print(f"next: python -m biorag.data.build_dense --corpus {out / 'corpus.parquet'} --out {out} --base {base}")


if __name__ == "__main__":
    main()
