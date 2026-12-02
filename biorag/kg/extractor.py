"""Triple and claim extractors (Person 3, contracts C7 and C11). STUB written by Person 5.

All LLM calls go through complete(..., role="extract", json=True). Drop triples whose head
or tail normalize() cannot map, or whose relation is not in relations.json.
"""
from __future__ import annotations

from biorag.common.schema import Doc, Triple

PROMPT_VERSION = "v1"


def extract(doc: Doc, qid: str | None) -> list[Triple]:
    """Triples stated in doc: layer="learned", source="llm", doc_ids=[doc.doc_id]."""
    raise NotImplementedError("biorag.kg.extractor.extract (Person 3)")


def extract_claims(text: str, qid: str) -> list[Triple]:
    """Claims made in an answer, as Triples (same prompt family and relation list)."""
    raise NotImplementedError("biorag.kg.extractor.extract_claims (Person 3)")
