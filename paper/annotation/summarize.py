"""Summarise the filled-in error-analysis sheet for the report.

    python paper/annotation/summarize.py

error_analysis.csv -> error-type counts per setup, as LaTeX rows for the error-analysis table (TODOs 29-30)

Labels: error_type is one of MISS, IGNORED, KG-WRONG, HEDGE, JUDGE, QUESTION, OTHER (see README.md).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
TYPES = ["MISS", "IGNORED", "KG-WRONG", "HEDGE", "JUDGE", "QUESTION", "OTHER"]
SETUPS = ["BM25 + dense", "Offline KG", "Query-time learning"]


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


if __name__ == "__main__":
    errors()
