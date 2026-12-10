"""2-hop graph retrieval over Person 3's KGStore, with hub pruning.

PrimeKG 2-hop neighbourhoods around common concepts (diabetes, hypertension) reach tens of
thousands of paths, so paths are ranked and cut to max_paths:
  1. bridge paths, which touch two or more query concepts, first
  2. paths with a document-backed edge next (forward.evidence_first), so what the reverse path
     learns reaches the context instead of losing to the many undocumented seed edges:
       promoted (default)  only edges corroborated by >= promotion_threshold articles (layer trusted)
       all                 any doc-backed edge, even a single-paper learned one
       off                 no evidence tier
     "all" put unverified single-paper extractions above every PrimeKG fact; on bench_v3 these
     misled the answer model (e.g. "leflunomide treats Felty syndrome").
  3. all-trusted before any-learned
  4. higher mean confidence
  5. shorter
"""
from __future__ import annotations

from typing import Iterable, Sequence

from biorag.common.schema import Path, Triple


def path_nodes(path: Path) -> set[str]:
    return {c for t in path.triples for c in (t.head, t.tail)}


EVIDENCE_MODES = ("promoted", "all", "off")


def _evidenced(t: Triple, mode: str) -> bool:
    if mode == "all":
        return bool(t.doc_ids)
    if mode == "promoted":
        return bool(t.doc_ids) and t.layer == "trusted"
    return False


def _rank_key(path: Path, query: set[str], evidence_first: str = "promoted"):
    ts = path.triples
    bridge = len(path_nodes(path) & query) >= 2
    evidenced = any(_evidenced(t, evidence_first) for t in ts)
    trusted = all(t.layer == "trusted" for t in ts)
    conf = sum(t.confidence for t in ts) / len(ts)
    return (not bridge, not evidenced, not trusted, -conf, len(ts))


def rank_paths(paths: Iterable[Path], concept_ids: Sequence[str], max_paths: int,
               evidence_first: str = "promoted") -> list[Path]:
    if evidence_first is False:  # YAML reads a bare `off` as false
        evidence_first = "off"
    if evidence_first not in EVIDENCE_MODES:
        raise ValueError(f"evidence_first must be one of {EVIDENCE_MODES}, got {evidence_first!r}")
    query = set(concept_ids)
    seen, unique = set(), []
    for p in paths:
        if not p.triples:
            continue
        key = tuple(t.key for t in p.triples)
        if key not in seen:
            seen.add(key)
            unique.append(p)
    unique.sort(key=lambda p: _rank_key(p, query, evidence_first))  # stable: ties keep KG order
    return unique[:max_paths]


def get_paths(kg, concept_ids: Sequence[str], hops: int = 2, layers: Sequence[str] = ("trusted", "learned"),
              max_paths: int = 200, evidence_first: str = "promoted") -> list[Path]:
    if not concept_ids:
        return []
    return rank_paths(kg.neighbors(list(concept_ids), hops, list(layers)), concept_ids, max_paths, evidence_first)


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
