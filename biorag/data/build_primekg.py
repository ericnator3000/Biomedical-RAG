"""Build relations.json, concepts.parquet and seed_kg.parquet from PrimeKG (spec Person 1 items 3-5).

Inputs (in --raw, default $BIORAG_DATA/raw):
    kg.csv               PrimeKG edge list (Harvard Dataverse doi:10.7910/DVN/IXA7BM, file 6180620)
    primekg_to_cui.csv   node_index -> UMLS CUI (team Drive / data/primekg_to_cui.csv)

Concept IDs: "UMLS:<CUI>" where the node maps to a CUI, else the spec's fallback "PKG:<node_index>".
Nodes that share a CUI merge into one concept; their other PrimeKG names become synonyms.

Edges: PrimeKG lists every edge in both directions. One direction is kept per edge, the head
being the node whose type comes first in TYPE_ORDER (so indication / contraindication /
off-label use / drug_effect run drug -> disease/effect, disease_phenotype_* run disease ->
phenotype, *_protein run X -> protein). Same-type relations keep (smaller ID, larger ID).
Every row is a Triple with layer="trusted", source="primekg", confidence=1.0, doc_ids=[].

    python -m biorag.data.build_primekg [--raw DIR] [--out DIR] [--exclude REL ...]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from biorag.common.paths import data_dir

TYPE_ORDER = ["drug", "exposure", "disease", "effect/phenotype", "anatomy", "pathway",
              "biological_process", "molecular_function", "cellular_component", "gene/protein"]
KG_COLUMNS = ["relation", "x_index", "x_type", "y_index", "y_type"]


def concept_ids(mapping: pd.DataFrame) -> pd.Series:
    """node_index -> concept ID (namespaced)."""
    cui = mapping["cui"].fillna("").astype(str).str.strip()
    return pd.Series(np.where(cui != "", "UMLS:" + cui, "PKG:" + mapping["node_index"].astype(str)),
                     index=mapping["node_index"].astype(np.int64))


def build_concepts(mapping: pd.DataFrame, cid: pd.Series) -> pd.DataFrame:
    m = mapping.assign(concept_id=cid.values,
                       rank=mapping["node_type"].map({t: i for i, t in enumerate(TYPE_ORDER)}).fillna(99))
    m = m.sort_values(["concept_id", "rank", "node_index"])
    rows = []
    for concept, g in m.groupby("concept_id", sort=True):
        names = list(dict.fromkeys(n.strip() for n in g["node_name"].astype(str) if n.strip()))
        rows.append((concept, names[0] if names else concept, names[1:], g["node_type"].iloc[0]))
    return pd.DataFrame(rows, columns=["concept_id", "preferred_name", "synonyms", "semantic_type"])


def build_edges(kg: pd.DataFrame, cid: pd.Series, exclude: set[str]) -> pd.DataFrame:
    kg = kg[~kg["relation"].isin(exclude)]
    rank = {t: i for i, t in enumerate(TYPE_ORDER)}
    x = cid.reindex(kg["x_index"].values).values
    y = cid.reindex(kg["y_index"].values).values
    rx = kg["x_type"].map(rank).fillna(99).values
    ry = kg["y_type"].map(rank).fillna(99).values
    # x is the head when its type ranks first, or (same rank) when its ID sorts first
    x_head = (rx < ry) | ((rx == ry) & (x <= y))
    head = np.where(x_head, x, y)
    tail = np.where(x_head, y, x)
    e = pd.DataFrame({"head": head, "relation": kg["relation"].values, "tail": tail})
    e = e[e["head"] != e["tail"]].drop_duplicates(["head", "relation", "tail"])
    return e.sort_values(["relation", "head", "tail"]).reset_index(drop=True)


def seed_table(edges: pd.DataFrame):
    import pyarrow as pa

    n = len(edges)
    schema = pa.schema([("head", pa.string()), ("relation", pa.string()), ("tail", pa.string()),
                        ("doc_ids", pa.list_(pa.string())), ("confidence", pa.float64()),
                        ("layer", pa.string()), ("source", pa.string()),
                        ("prompt_version", pa.string()), ("first_seen_qid", pa.string())])
    return pa.table({
        "head": pa.array(edges["head"].values, pa.string()),
        "relation": pa.array(edges["relation"].values, pa.string()),
        "tail": pa.array(edges["tail"].values, pa.string()),
        "doc_ids": pa.array([[]] * n, pa.list_(pa.string())),
        "confidence": pa.array(np.ones(n), pa.float64()),
        "layer": pa.array(["trusted"] * n, pa.string()),
        "source": pa.array(["primekg"] * n, pa.string()),
        "prompt_version": pa.nulls(n, pa.string()),
        "first_seen_qid": pa.nulls(n, pa.string()),
    }, schema=schema)


def main(argv=None) -> None:
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=str(data_dir() / "raw"))
    ap.add_argument("--mapping", default=None, help="primekg_to_cui.csv (default: <raw>/, then data/)")
    ap.add_argument("--out", default=str(data_dir()))
    ap.add_argument("--exclude", nargs="*", default=[], help="PrimeKG relations to leave out of the seed KG")
    a = ap.parse_args(argv)
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mapping_path = Path(a.mapping) if a.mapping else next(
        p for p in (raw / "primekg_to_cui.csv", Path("data/primekg_to_cui.csv")) if p.exists())

    mapping = pd.read_csv(mapping_path, dtype={"cui": str, "node_name": str, "node_type": str})
    cid = concept_ids(mapping)
    concepts = build_concepts(mapping, cid)
    concepts.to_parquet(out / "concepts.parquet", index=False)
    print(f"concepts.parquet: {len(concepts)} concepts "
          f"({concepts.concept_id.str.startswith('UMLS:').mean():.1%} UMLS)")

    kg = pd.read_csv(raw / "kg.csv", usecols=KG_COLUMNS, low_memory=False)
    relations = sorted(kg["relation"].unique().tolist())
    (out / "relations.json").write_text(json.dumps(relations, indent=1), encoding="utf-8")
    print(f"relations.json: {len(relations)} relations")

    edges = build_edges(kg, cid, set(a.exclude))
    del kg
    pq.write_table(seed_table(edges), out / "seed_kg.parquet", row_group_size=200_000)
    print(f"seed_kg.parquet: {len(edges)} triples")
    print(edges["relation"].value_counts().to_string())


if __name__ == "__main__":
    main()
