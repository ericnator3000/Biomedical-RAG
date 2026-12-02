"""Naive verifiers (Person 5 item 6), baselines for the LLM judge. Same inputs as verify().

    verify_flag_all  every claim is "unsupported"
    verify_cooccur   a claim is "unsupported" if its head and tail names never appear in the
                     same hit, else "passage" (plain case-insensitive string match on
                     kg.name(); no LLM, no KG lookup)
"""
from __future__ import annotations

from biorag.common.schema import ClaimLabel
from biorag.verify.common import claim_text, claims_of, doc_text, hit_docs


def verify_flag_all(answer: str, hits, kg, qid: str) -> list[ClaimLabel]:
    return [ClaimLabel(claim_text(t, kg), t, "unsupported") for t in claims_of(answer, qid)]


def verify_cooccur(answer: str, hits, kg, qid: str) -> list[ClaimLabel]:
    claims = claims_of(answer, qid)
    if not claims:
        return []
    texts = [doc_text(d).lower() for d in hit_docs(hits)]
    labels = []
    for t in claims:
        head, tail = kg.name(t.head).lower(), kg.name(t.tail).lower()
        together = any(head in x and tail in x for x in texts)
        labels.append(ClaimLabel(claim_text(t, kg), t, "passage" if together else "unsupported"))
    return labels
