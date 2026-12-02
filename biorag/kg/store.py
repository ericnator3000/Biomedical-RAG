"""KGStore (Person 3, contract C6). STUB written by Person 5: replace the bodies, keep the signatures.

Rules: add() merges on (head, relation, tail), appends new doc_ids, updates confidence,
and promotes learned -> trusted once distinct article IDs >= cfg.kg.promotion_threshold.
"""
from __future__ import annotations

from biorag.common.schema import Path, Triple


class KGStore:
    @classmethod
    def load(cls, path: str) -> "KGStore":
        """Parquet of Triple rows."""
        raise NotImplementedError("KGStore.load (Person 3)")

    def save(self, path: str) -> None:
        """Snapshot to parquet."""
        raise NotImplementedError("KGStore.save (Person 3)")

    def add(self, t: Triple) -> str:
        """Returns "added" | "corroborated" | "promoted"."""
        raise NotImplementedError("KGStore.add (Person 3)")

    def has_edge(self, head: str, relation: str, tail: str, layers) -> Triple | None:
        raise NotImplementedError("KGStore.has_edge (Person 3)")

    def neighbors(self, concept_ids, hops: int, layers) -> list[Path]:
        raise NotImplementedError("KGStore.neighbors (Person 3)")

    def docs_for(self, t: Triple) -> list[str]:
        raise NotImplementedError("KGStore.docs_for (Person 3)")

    def to_networkx(self, layers):
        """nx.MultiDiGraph; node = concept ID, edge attr = Triple."""
        raise NotImplementedError("KGStore.to_networkx (Person 3)")

    def size(self) -> dict:
        """{"trusted": int, "learned": int}"""
        raise NotImplementedError("KGStore.size (Person 3)")

    def name(self, concept_id: str) -> str:
        """Preferred name, for prompts."""
        raise NotImplementedError("KGStore.name (Person 3)")
