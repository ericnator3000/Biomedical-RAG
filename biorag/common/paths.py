"""Where files live. Owned by Person 5.

Data files (corpus, KG, indexes, LLM cache) live under $BIORAG_DATA, default ./data_local
(the same default as biorag.forward.linker.data_dir). Experiment outputs go under
$BIORAG_RUNS, default ./runs. Both directories are gitignored.
"""
from __future__ import annotations

import os
from pathlib import Path


def data_dir() -> Path:
    return Path(os.environ.get("BIORAG_DATA", "data_local"))


def shared_dir() -> Path:
    """LLM cache and spend file: $BIORAG_SHARED if set, else $BIORAG_DATA.

    Set it when $BIORAG_DATA points at a second data directory (e.g. data_recent/) so both
    directories share one LLM cache and one spending total.
    """
    return Path(os.environ.get("BIORAG_SHARED") or data_dir())


def data_path(rel: str | os.PathLike) -> Path:
    """Resolve a data file name from a config (e.g. kg.seed_path) against $BIORAG_DATA.

    Absolute paths, and relative paths that already exist from the working directory
    (e.g. "tests/fixtures/seed_kg.parquet"), are returned unchanged.
    """
    p = Path(rel)
    if p.is_absolute() or p.exists():
        return p
    return data_dir() / p


def runs_dir() -> Path:
    return Path(os.environ.get("BIORAG_RUNS", "runs"))


def run_dir(exp_id: str) -> Path:
    """runs/<exp_id>/ : records.jsonl, config.yaml, metrics.json, cost.json, kg_final.parquet."""
    return runs_dir() / exp_id
