"""Summarise the filled-in label sheets for the report.

    python paper/annotation/summarize.py

error_analysis.csv  -> error-type counts per setup, as LaTeX rows for the error-analysis table (TODO 29-30)
benchmark_check.csv -> per-question agreement and Cohen's kappa between annotators A and B (TODO 9)

Labels: error_type is one of MISS, IGNORED, KG-WRONG, HEDGE, JUDGE, QUESTION, OTHER (see README.md);
the benchmark-check columns take y / n (answer_unique also accepts "unsure").
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
TYPES = ["MISS", "IGNORED", "KG-WRONG", "HEDGE", "JUDGE", "QUESTION", "OTHER"]
SETUPS = ["BM25 + dense", "Offline KG", "Query-time learning"]


def kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n ** 2
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def errors():
    df = pd.read_csv(HERE / "error_analysis.csv", dtype=str).fillna("")
    df["error_type"] = df["error_type"].str.strip().str.upper()
    unlabeled = (df["error_type"] == "").sum()
    bad = sorted(set(df["error_type"]) - set(TYPES) - {""})
    if unlabeled or bad:
        print(f"error_analysis.csv: {unlabeled} rows unlabeled; unknown labels: {bad}")
    for t in TYPES:
        cells = []
        for s in SETUPS:
            sub = df[df["setup"] == s]
            k = (sub["error_type"] == t).sum()
            cells.append(f"{k} ({100 * k / max(len(sub), 1):.0f})")
        print(" & ".join([t.capitalize() if t != "KG-WRONG" else "KG-wrong"] + cells) + r" \\")


def agreement():
    df = pd.read_csv(HERE / "benchmark_check.csv", dtype=str).fillna("")
    for col in ("hop1_supported", "hop2_supported", "answer_unique"):
        a = df[f"A_{col}"].str.strip().str.lower()
        b = df[f"B_{col}"].str.strip().str.lower()
        done = (a != "") & (b != "")
        if not done.any():
            print(f"{col}: not labelled yet")
            continue
        a, b = list(a[done]), list(b[done])
        agree = sum(x == y for x, y in zip(a, b))
        yes_both = sum(x == y == "y" for x, y in zip(a, b))
        print(f"{col}: n={len(a)}  agreement={agree}/{len(a)}  kappa={kappa(a, b):.2f}  both say yes={yes_both}")


if __name__ == "__main__":
    errors()
    print()
    agreement()
