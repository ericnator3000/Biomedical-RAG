"""Reverse ingest and random population (Person 3, contract C10). STUB written by Person 5."""
from __future__ import annotations

from biorag.common.schema import Doc, IngestReport


def ingest(docs: list[Doc], qid: str, kg, cfg) -> IngestReport:
    """extract() every doc and kg.add() each triple."""
    raise NotImplementedError("biorag.kg.reverse.ingest (Person 3)")


def populate_random(kg, n_docs: int, seed: int, qid: str) -> IngestReport:
    """Same ingest logic on corpus.sample(n_docs, seed)."""
    raise NotImplementedError("biorag.kg.reverse.populate_random (Person 3)")
