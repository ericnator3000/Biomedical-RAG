"""Person 3 contract tests on the shared fixture (spec Done checklist) plus the fan-out cap."""
import json
from pathlib import Path

import pandas as pd
import pytest

from biorag.common import llm
from biorag.common.schema import Path as KGPath
from biorag.common.schema import Triple
from biorag.data import corpus
from biorag.kg import extractor
from biorag.kg.cache import coverage
from biorag.kg.store import KGStore

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
LISINOPRIL, METFORMIN = "UMLS:C0065374", "UMLS:C0025598"


@pytest.fixture(autouse=True)
def fixture_data(monkeypatch):
    monkeypatch.setenv("BIORAG_DATA", str(FIXTURES))
    corpus.reset()
    yield
    corpus.reset()
    llm.set_mock(None)


def test_load_seed_and_neighbors():
    kg = KGStore.load("seed_kg.parquet")
    assert kg.size() == {"trusted": 50, "learned": 0}
    assert kg.name(LISINOPRIL).lower() == "lisinopril"
    paths = kg.neighbors([LISINOPRIL], 2, ["trusted"])
    assert paths and all(isinstance(p, KGPath) and 1 <= len(p.triples) <= 2 for p in paths)
    assert all(LISINOPRIL in (p.triples[0].head, p.triples[0].tail) for p in paths)


def test_coverage_needs_document_evidence_by_default():
    kg = KGStore.load("seed_kg.parquet")
    assert kg.require_document_evidence  # configs/default.yaml kg.coverage: docs
    d = coverage(kg, [LISINOPRIL])
    assert not d.hit and d.missing == [LISINOPRIL]  # seed edges have no documents
    seed_edge = next(iter(kg.triples.values()))
    kg.add(Triple(seed_edge.head, seed_edge.relation, seed_edge.tail, ["PMID:1"], 0.9))
    assert coverage(kg, [seed_edge.head]).hit


def test_extract_on_fixture_docs_uses_relation_vocabulary(monkeypatch):
    relations = set(json.loads((FIXTURES / "relations.json").read_text()))
    concepts = pd.read_parquet(FIXTURES / "concepts.parquet")
    by_name = {n.lower(): c for c, n in zip(concepts.concept_id, concepts.preferred_name)}
    monkeypatch.setattr(extractor, "_normalize", lambda names: [by_name.get(n.lower()) for n in names])

    def mock(prompt, role, json_mode):
        assert role == "extract" and json_mode
        return json.dumps({"triples": [
            {"head": "Lisinopril", "relation": "indication", "tail": "hypertensive disorder", "confidence": 0.9},
            {"head": "Metformin", "relation": "contraindication", "tail": "lactic acidosis", "confidence": 0.8},
            {"head": "Metformin", "relation": "cures", "tail": "lactic acidosis", "confidence": 0.8},   # bad relation
            {"head": "Unobtainium", "relation": "indication", "tail": "lactic acidosis", "confidence": 0.8},  # unmapped
        ]})
    llm.set_mock(mock)
    monkeypatch.setenv("BIORAG_LLM_MODEL", "mock")
    docs = corpus.sample(5, seed=0)
    for doc in docs:
        triples = extractor.extract(doc, "q0001")
        assert len(triples) == 2
        for t in triples:
            assert t.relation in relations and t.layer == "learned" and t.source == "llm"
            assert t.doc_ids == [doc.doc_id] and t.prompt_version == extractor.PROMPT_VERSION
    kg = KGStore.load("seed_kg.parquet")
    for doc in docs[:2]:  # the same triple from two different articles is promoted
        statuses = [kg.add(t) for t in extractor.extract(doc, "q0001")]
    assert "promoted" in statuses or kg.has_edge(METFORMIN, "contraindication", "UMLS:C0001125", ["trusted"])


def test_fanout_cap_keeps_bridges_and_evidence_first():
    kg = KGStore()
    kg.max_fanout = 5
    q1, hub, q2 = "PKG:1", "PKG:2", "PKG:3"
    kg.add(Triple(q1, "drug_protein", hub, layer="trusted", source="primekg"))
    for i in range(100):
        kg.add(Triple(hub, "protein_protein", f"PKG:{1000 + i}", layer="trusted", source="primekg"))
    kg.add(Triple(q2, "drug_protein", hub, layer="trusted", source="primekg"))          # bridge q1-hub-q2
    kg.add(Triple(hub, "protein_protein", "PKG:9999", ["PMID:7"], 0.7))                 # doc-backed edge
    two_hop = [p for p in kg.neighbors([q1, q2], 2, ["trusted", "learned"]) if len(p.triples) == 2]
    from_q1 = [p.triples[1] for p in two_hop if p.triples[0].head == q1]
    assert any(t.head == q2 for t in from_q1)                      # bridge kept
    assert any(t.tail == "PKG:9999" for t in from_q1)              # evidence edge kept despite insertion order
    assert len(from_q1) <= kg.max_fanout + 1                       # cap (+ the bridge)
    kg.max_fanout = None
    assert len(kg.neighbors([q1], 2, ["trusted", "learned"])) > 100  # uncapped
