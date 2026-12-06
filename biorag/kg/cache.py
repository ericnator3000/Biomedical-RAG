from biorag.common.schema import CacheDecision

"""Checks if all query concepts are covered by the selected hraph layers; optionally requires supporting doc evidence"""
def coverage(kg, concept_ids) -> CacheDecision:
    concepts = list(dict.fromkeys(concept_ids))
    missing = []
    for concept in concepts:
        covered = any(not kg.require_document_evidence or t.doc_ids
                      for t in kg._edges(concept, kg.layers))
        if not covered:
            missing.append(concept)
    return CacheDecision(hit = bool(concepts) and not missing, missing=missing)

    
        