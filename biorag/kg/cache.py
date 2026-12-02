"""Cache check (Person 3, contract C9). STUB written by Person 5."""
from __future__ import annotations

from biorag.common.schema import CacheDecision


def coverage(kg, concept_ids: list[str]) -> CacheDecision:
    """hit=True when every concept has at least one edge in the layers being read."""
    raise NotImplementedError("biorag.kg.cache.coverage (Person 3)")
