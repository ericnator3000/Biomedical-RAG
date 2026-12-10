"""Person 1 contract tests on the shared fixture (tests/fixtures is a small $BIORAG_DATA)."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from biorag.common.schema import Doc, Hit
from biorag.data import corpus, retrieval

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
DOC_ID = re.compile(r"^(PMID:\d+|PMC\d+#p\d+)$")
CONCEPT_ID = re.compile(r"^(UMLS:C\d{7}|PKG:\d+)$")


@pytest.fixture(autouse=True)
def fixture_data(monkeypatch):
    monkeypatch.setenv("BIORAG_DATA", str(FIXTURES))
    corpus.reset()
    retrieval.reset()
    yield
    corpus.reset()
    retrieval.reset()
    retrieval.set_query_encoder(None)


def test_corpus_api():
    ids = corpus.ids()
    assert len(ids) == 20 and len(set(ids)) == 20 and all(DOC_ID.match(i) for i in ids)
    d = corpus.get(ids[0])
    assert isinstance(d, Doc) and d.doc_id == ids[0] and d.text and isinstance(d.year, int)
    assert corpus.get("PMID:0") is None
    a, b = corpus.sample(5, seed=1), corpus.sample(5, seed=1)
    assert [x.doc_id for x in a] == [x.doc_id for x in b] and len({x.doc_id for x in a}) == 5
    assert [x.doc_id for x in corpus.sample(5, seed=2)] != [x.doc_id for x in a]


def test_bm25_search_returns_k_valid_hits():
    hits = retrieval.bm25_search("NSAID kidney injury", 10)
    assert len(hits) == 10 and all(isinstance(h, Hit) and h.source == "bm25" for h in hits)
    assert all(DOC_ID.match(h.doc_id) and corpus.get(h.doc_id) for h in hits)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    top = retrieval.bm25_search("metformin lactic acidosis", 3)
    assert "metformin" in (corpus.get(top[0].doc_id).text + corpus.get(top[0].doc_id).title).lower()


def test_dense_search_with_stand_in_encoder():
    emb = np.load(FIXTURES / "dense.npy")
    ids = json.loads((FIXTURES / "dense_ids.json").read_text())
    retrieval.set_query_encoder(lambda text: emb[3])  # a doc's own vector must rank it first
    hits = retrieval.dense_search("anything", 10)
    assert len(hits) == 10 and hits[0].doc_id == ids[3] and all(h.source == "dense" for h in hits)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)
    got = retrieval.doc_embeddings([ids[5], "PMID:0"])
    assert np.allclose(got[0], emb[5]) and not got[1].any()


@pytest.mark.models
def test_dense_search_real_medcpt():
    hits = retrieval.dense_search("NSAID kidney injury", 10)
    assert len(hits) == 10 and all(DOC_ID.match(h.doc_id) for h in hits)
    q = retrieval.encode_query("metformin and lactic acidosis")
    assert q.shape == (768,) and q.dtype == np.float32
    best = retrieval.dense_search("metformin associated lactic acidosis", 1)[0]
    assert "metformin" in corpus.get(best.doc_id).text.lower()


def test_concepts_and_seed_kg_have_spec_columns():
    concepts = pd.read_parquet(FIXTURES / "concepts.parquet")
    assert list(concepts.columns) == ["concept_id", "preferred_name", "synonyms", "semantic_type"]
    assert concepts.concept_id.map(lambda c: bool(CONCEPT_ID.match(c))).all()
    seed = pd.read_parquet(FIXTURES / "seed_kg.parquet")
    assert list(seed.columns) == ["head", "relation", "tail", "doc_ids", "confidence", "layer", "source",
                                  "prompt_version", "first_seen_qid"]
    assert len(seed) == 50
    assert (seed.layer == "trusted").all() and (seed.source == "primekg").all() and (seed.confidence == 1.0).all()
    assert seed.doc_ids.map(len).eq(0).all()
    relations = json.loads((FIXTURES / "relations.json").read_text())
    assert set(seed.relation) <= set(relations)
    assert set(seed["head"]) | set(seed["tail"]) <= set(concepts.concept_id)


def test_heldout_drops_every_edge_between_hop_concepts():
    import pyarrow as pa

    from biorag.common.schema import Question
    from biorag.data.build_heldout_kg import drop_pairs, hop_pairs

    q = Question("q0001", "?", "X", [], [], ["D", "indication_rev", "X", "drug_effect", "E"], "t2", 0)
    t = pa.table({"head": ["X", "X", "E", "X", "D"], "relation": ["indication", "drug_effect", "other", "r", "r"],
                  "tail": ["D", "E", "X", "Z", "E"]})
    assert drop_pairs(t, hop_pairs([q])).to_pylist() == [{"head": "X", "relation": "r", "tail": "Z"},
                                                        {"head": "D", "relation": "r", "tail": "E"}]
