"""Helpers shared by the verifiers."""
from __future__ import annotations

import importlib

from biorag.common.schema import Doc, Triple

ALL_LAYERS = ["trusted", "learned"]


def claims_of(answer: str, qid: str) -> list[Triple]:
    """Person 3's extract_claims, deduplicated on (head, relation, tail), order kept."""
    if not answer or not answer.strip():
        return []
    claims = importlib.import_module("biorag.kg.extractor").extract_claims(answer, qid)
    return list({t.key: t for t in claims}.values())


def claim_text(t: Triple, kg) -> str:
    return f"{kg.name(t.head)} {t.relation.replace('_', ' ')} {kg.name(t.tail)}"


def hit_docs(hits) -> list[Doc]:
    """The hits' Docs from Person 1's corpus, best hit first; unknown IDs are skipped."""
    corpus = importlib.import_module("biorag.data.corpus")
    docs = (corpus.get(h.doc_id) for h in hits)
    return [d for d in docs if d is not None]


def doc_text(d: Doc) -> str:
    return f"{d.title}. {d.text}" if d.title else d.text
