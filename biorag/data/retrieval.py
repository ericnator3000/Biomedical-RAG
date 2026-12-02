"""Search functions (Person 1 items 6-7). STUB written by Person 5: replace the bodies, keep the signatures.

Each loads its index once and returns hits sorted by score, best first.
"""
from __future__ import annotations

import numpy as np

from biorag.common.schema import Hit


def bm25_search(text: str, k: int) -> list[Hit]:
    """BM25 over corpus.parquet (bm25s index); Hit.source == "bm25"."""
    raise NotImplementedError("biorag.data.retrieval.bm25_search (Person 1)")


def dense_search(text: str, k: int) -> list[Hit]:
    """MedCPT query encoder vs. article embeddings; Hit.source == "dense"."""
    raise NotImplementedError("biorag.data.retrieval.dense_search (Person 1)")


def encode_query(text: str) -> np.ndarray:
    """MedCPT Query encoder embedding of text."""
    raise NotImplementedError("biorag.data.retrieval.encode_query (Person 1)")
