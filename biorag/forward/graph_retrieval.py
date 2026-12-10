"""2-hop graph retrieval over Person 3's KGStore, with hub pruning.

PrimeKG 2-hop neighbourhoods around common concepts (diabetes, hypertension) reach tens of
thousands of paths, so paths are ranked and cut to max_paths:
  1. bridge paths, which touch two or more query concepts, first
  2. paths with a document-backed edge (learned from a passage) next, so what the reverse path
     learns reaches the context instead of losing to the many undocumented seed edges
  3. all-trusted before any-learned
  4. higher mean confidence
  5. shorter
"""
from __future__ import annotations

from typing import Iterable, Sequence

from biorag.common.schema import Path, Triple


def path_nodes(path: Path) -> set[str]:
    return {c for t in path.triples for c in (t.head, t.tail)}


def _rank_key(path: Path, query: set[str]):
    ts = path.triples
    bridge = len(path_nodes(path) & query) >= 2
    evidenced = any(t.doc_ids for t in ts)
    trusted = all(t.layer == "trusted" for t in ts)
    conf = sum(t.confidence for t in ts) / len(ts)
    return (not bridge, not evidenced, not trusted, -conf, len(ts))


def rank_paths(paths: Iterable[Path], concept_ids: Sequence[str], max_paths: int) -> list[Path]:
    query = set(concept_ids)
    seen, unique = set(), []
    for p in paths:
        if not p.triples:
            continue
        key = tuple(t.key for t in p.triples)
        if key not in seen:
            seen.add(key)
            unique.append(p)
    unique.sort(key=lambda p: _rank_key(p, query))  # stable: ties keep KG order
    return unique[:max_paths]


def get_paths(kg, concept_ids: Sequence[str], hops: int = 2, layers: Sequence[str] = ("trusted", "learned"),
              max_paths: int = 200) -> list[Path]:
    if not concept_ids:
        return []
    return rank_paths(kg.neighbors(list(concept_ids), hops, list(layers)), concept_ids, max_paths)


def relation_text(relation: str) -> str:
    return relation.replace("_", " ")


def triple_text(t: Triple, kg) -> str:
    return f"{kg.name(t.head)} {relation_text(t.relation)} {kg.name(t.tail)}"


def path_to_text(path: Path, kg) -> str:
    return "; ".join(triple_text(t, kg) for t in path.triples)


def unique_triples(paths: Iterable[Path]) -> list[Triple]:
    seen, out = set(), []
    for p in paths:
        for t in p.triples:
            if t.key not in seen:
                seen.add(t.key)
                out.append(t)
    return out
