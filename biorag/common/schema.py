"""Shared types for every module. Owned by Person 5; changes go through the group chat.

Written exactly as specified in "Biomedical-RAG Build Specs" (Shared conventions).

ID formats
----------
- Concept ID: "UMLS:C0011849" (fallback "PKG:<primekg_node_index>").
- Doc ID: abstracts "PMID:12345678"; full-text chunks "PMC1234567#p4".
  Article ID = doc_id.split("#")[0].
- Query ID: "q0001".."q9999".
- Relation: a string from data/relations.json, or "other".
"""
from __future__ import annotations

from dataclasses import dataclass, field

LAYERS = ("trusted", "learned")
HIT_SOURCES = ("bm25", "dense", "kg", "rrf", "ppr")
CLAIM_LABELS = ("graph", "passage", "unsupported")


def article_id(doc_id: str) -> str:
    """Article-level ID used by gold labels and recall ("PMC123#p4" -> "PMC123")."""
    return doc_id.split("#")[0]


@dataclass
class Doc:
    doc_id: str
    title: str
    text: str
    year: int | None = None


@dataclass
class Hit:
    doc_id: str
    score: float
    source: str  # one of HIT_SOURCES


@dataclass
class LinkedEntity:
    span: str
    start: int
    end: int
    concept_id: str
    score: float


@dataclass
class Triple:
    head: str
    relation: str
    tail: str
    doc_ids: list[str] = field(default_factory=list)
    confidence: float = 1.0
    layer: str = "learned"  # "trusted" | "learned"
    source: str = "llm"  # "primekg" | "llm"
    prompt_version: str | None = None
    first_seen_qid: str | None = None

    @property
    def key(self) -> tuple[str, str, str]:
        """Identity key: (head, relation, tail)."""
        return (self.head, self.relation, self.tail)


@dataclass
class Path:
    triples: list[Triple]  # length 1 or 2


@dataclass
class CacheDecision:
    hit: bool
    missing: list[str]  # concept IDs with no KG coverage


@dataclass
class ForwardResult:
    entities: list[LinkedEntity]
    paths: list[Path]
    hits: list[Hit]  # ranked best first
    context: str


@dataclass
class IngestReport:
    added: int
    corroborated: int
    promoted: int


@dataclass
class Question:
    qid: str
    question: str
    answer: str
    aliases: list[str]
    gold_doc_ids: list[str]
    hop_chain: list[str]
    template: str
    stream_idx: int


@dataclass
class ClaimLabel:
    claim: str
    triple: Triple | None
    label: str  # one of CLAIM_LABELS


@dataclass
class RunRecord:
    qid: str
    stream_idx: int
    exp_id: str
    config_hash: str
    hits: list[Hit]
    answer: str
    claim_labels: list[ClaimLabel]
    kg_size: dict
    cost: dict
