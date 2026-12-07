"""Build the shared test fixture in tests/fixtures/ from the full data (spec Person 1 rules).

    python -m biorag.data.build_fixtures [--data DIR] [--out tests/fixtures]

Writes a self-contained $BIORAG_DATA directory that every contract test can point at:
    corpus.parquet       20 PubMed abstracts about the diabetes / metformin / lisinopril theme
    seed_kg.parquet      up to 50 seed triples among the theme's concepts (same rows as the full seed)
    concepts.parquet     those concepts plus a few extra linker targets (rows copied from the full file)
    relations.json       the full PrimeKG relation list
    bm25/                bm25s index over the 20 docs (+ doc_ids.json)
    dense.npy, dense_ids.json   the docs' real MedCPT Article embeddings
    bench/questions.jsonl       3 questions whose gold articles are fixture docs
Needs the full $BIORAG_DATA (corpus.parquet, bm25/, dense.npy or raw/medcpt/, seed_kg.parquet,
concepts.parquet, relations.json).
"""
from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from biorag.common.schema import Question

T2DM, METFORMIN, LISINOPRIL = "UMLS:C0011860", "UMLS:C0025598", "UMLS:C0065374"
NEPHROPATHY, LACTIC, ANGIOEDEMA = "UMLS:C0011881", "UMLS:C0001125", "UMLS:C0002994"
HYPERTENSION, DIABETES, CKD = "UMLS:C0020538", "UMLS:C0011849", "UMLS:C0022661"
CORE = [T2DM, METFORMIN, LISINOPRIL, NEPHROPATHY, LACTIC, ANGIOEDEMA, HYPERTENSION, DIABETES, CKD]
RELATIONS = {"indication", "contraindication", "drug_effect", "disease_disease", "off-label use"}
QUERIES = [  # (BM25 query, docs taken)
    ("metformin lactic acidosis", 5),
    ("lisinopril diabetic nephropathy", 5),
    ("lisinopril angioedema", 4),
    ("metformin type 2 diabetes", 3),
    ("lisinopril hypertension", 3),
]
N_DOCS, N_TRIPLES = 20, 50


def _pick_triples(seed: pd.DataFrame) -> pd.DataFrame:
    core = set(CORE)
    s = seed[seed.relation.isin(RELATIONS)]
    inside = s[s["head"].isin(core) & s["tail"].isin(core)]
    touching = s[(s["head"].isin(core) | s["tail"].isin(core)) & ~s.index.isin(inside.index)]
    # one-hop neighbours of the drugs make 2-hop paths through the core concepts
    picked = pd.concat([inside, touching.groupby("relation", group_keys=False).head(10)])
    return picked.drop_duplicates(["head", "relation", "tail"]).head(N_TRIPLES)


def _pick_docs(data: Path) -> list[str]:
    import os

    os.environ["BIORAG_DATA"] = str(data)
    from biorag.data import retrieval

    retrieval.reset()
    docs: list[str] = []
    for query, n in QUERIES:
        hits = [h.doc_id for h in retrieval.bm25_search(query, 50) if h.doc_id.startswith("PMID:")]
        docs += [d for d in hits if d not in docs][:n]
    return docs[:N_DOCS]


def _embeddings(data: Path, doc_ids: list[str]) -> np.ndarray:
    if (data / "dense.npy").exists():
        emb = np.load(data / "dense.npy", mmap_mode="r")
        row = {d: i for i, d in enumerate(json.loads((data / "dense_ids.json").read_text()))}
    else:  # Person 1's abstract-only embedding run, keyed by bare PMID
        emb = np.load(data / "raw" / "medcpt" / "embeddings.npy", mmap_mode="r")
        row = {"PMID:" + p: i for i, p in enumerate(json.loads((data / "raw" / "medcpt" / "pmids.json").read_text()))}
    return np.stack([np.asarray(emb[row[d]], dtype=np.float32) for d in doc_ids])


def _questions(corpus: pd.DataFrame) -> list[Question]:
    def gold(*terms):
        text = (corpus.title + " " + corpus.text).str.lower()
        mask = np.logical_and.reduce([text.str.contains(t) for t in terms])
        return corpus.doc_id[mask].tolist()[:3]

    return [
        Question("q0001", "Which ACE inhibitor indicated for hypertension is also used off-label for diabetic nephropathy?",
                 "lisinopril", [], gold("lisinopril", "nephropathy"),
                 [NEPHROPATHY, "off-label use_rev", LISINOPRIL, "indication", HYPERTENSION], "fixture", 0),
        Question("q0002", "Which serious metabolic adverse event is metformin contraindicated in?",
                 "lactic acidosis", [], gold("metformin", "lactic acidosis"),
                 [METFORMIN, "contraindication", LACTIC], "fixture", 1),
        Question("q0003", "Which swelling reaction is a known contraindication of lisinopril?",
                 "angioedema", [], gold("lisinopril", "angioedema"),
                 [LISINOPRIL, "contraindication", ANGIOEDEMA], "fixture", 2),
    ]


def main(argv=None) -> None:
    import pyarrow.parquet as pq

    from biorag.data.build_bm25 import build as build_bm25

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data_local")
    ap.add_argument("--out", default="tests/fixtures")
    a = ap.parse_args(argv)
    data, out = Path(a.data), Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    (out / "bench").mkdir(parents=True)

    seed = pq.read_table(data / "seed_kg.parquet").to_pandas()
    triples = _pick_triples(seed)
    pq.write_table(pq.read_table(data / "seed_kg.parquet").take(triples.index.to_numpy()), out / "seed_kg.parquet")

    concepts = pd.read_parquet(data / "concepts.parquet")
    keep = set(triples["head"]) | set(triples["tail"]) | set(CORE)
    concepts[concepts.concept_id.isin(keep)].reset_index(drop=True).to_parquet(out / "concepts.parquet", index=False)
    shutil.copy(data / "relations.json", out / "relations.json")

    doc_ids = _pick_docs(data)
    full = pq.read_table(data / "corpus.parquet").to_pandas()
    corpus = full.set_index("doc_id").loc[doc_ids].reset_index()
    corpus.to_parquet(out / "corpus.parquet", index=False)
    build_bm25(out / "corpus.parquet", out / "bm25")
    np.save(out / "dense.npy", _embeddings(data, doc_ids))
    (out / "dense_ids.json").write_text(json.dumps(doc_ids), encoding="utf-8")

    qs = _questions(corpus)
    with open(out / "bench" / "questions.jsonl", "w", encoding="utf-8") as f:
        for q in qs:
            f.write(json.dumps(asdict(q)) + "\n")
    (out / "bench" / "streams.json").write_text(json.dumps({"shuffled": ["q0003", "q0001", "q0002"]}), encoding="utf-8")
    (out / "bench" / "splits.json").write_text(json.dumps({"dev": ["q0001"], "test": ["q0002", "q0003"]}), encoding="utf-8")
    print(f"fixture: {len(corpus)} docs, {len(triples)} triples, {concepts.concept_id.isin(keep).sum()} concepts, "
          f"gold per question {[len(q.gold_doc_ids) for q in qs]} -> {out}")


if __name__ == "__main__":
    main()
