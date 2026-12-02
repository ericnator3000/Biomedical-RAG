"""Corpus API (Person 1, spec item 2). STUB written by Person 5: replace the bodies, keep the signatures."""
from __future__ import annotations

from biorag.common.schema import Doc


def get(doc_id: str) -> Doc:
    """The Doc with this ID from $BIORAG_DATA/corpus.parquet."""
    raise NotImplementedError("biorag.data.corpus.get (Person 1)")


def ids() -> list[str]:
    """Every doc_id in the corpus."""
    raise NotImplementedError("biorag.data.corpus.ids (Person 1)")


def sample(n: int, seed: int) -> list[Doc]:
    """n docs drawn uniformly at random with this seed (used by populate_random)."""
    raise NotImplementedError("biorag.data.corpus.sample (Person 1)")
