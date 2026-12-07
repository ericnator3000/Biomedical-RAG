"""Cache check (contract C9): coverage(kg, concept_ids) -> CacheDecision.

A concept is covered when it has an edge in the layers being read (kg.layers). With
kg.require_document_evidence (config kg.coverage: docs, the default) the edge must also have
supporting documents: seed PrimeKG edges have none and cover nearly every concept, so counting
them would make every query a cache hit and the reverse path would never run.
"""
from biorag.common.schema import CacheDecision


def _covered(kg, concept) -> bool:
    layers = set(kg.layers)
    if kg.require_document_evidence:
        evidence = getattr(kg, "evidence", None)
        if evidence is not None:  # KGStore keeps an index of doc-backed edges per concept
            return any(kg.triples[k].layer in layers and kg.triples[k].doc_ids for k in evidence.get(concept, ()))
        return any(t.doc_ids for t in kg._edges(concept, layers))
    return any(True for _ in kg._edges(concept, layers))


def coverage(kg, concept_ids) -> CacheDecision:
    concepts = list(dict.fromkeys(concept_ids))
    missing = [c for c in concepts if not _covered(kg, c)]
    return CacheDecision(hit=bool(concepts) and not missing, missing=missing)
