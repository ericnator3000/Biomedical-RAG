"""Person 5 integration tests: the pipeline against other people's real modules.

Each test skips itself until the module it needs has landed, so it starts running
automatically after the corresponding merge.
"""
import sys

import pytest
from pathlib import Path

from biorag.common import config, cost, llm
from biorag.common.paths import run_dir
from biorag.common.records import read_records
from biorag.common.schema import Question
from tests.pipeline import fakes

QUESTION = Question("q0001", "Which complication of type 2 diabetes is treated by lisinopril?",
                    "diabetic nephropathy", [], ["PMID:3"], [], "t1", 0)


@pytest.mark.parametrize("strategy", ["naive", "append", "rrf", "ppr"])
@pytest.mark.parametrize("verifier", ["llm", "cooccur"])
def test_run_query_with_real_forward_path(tmp_path, monkeypatch, strategy, verifier):
    """Person 2's forward.run (on Person 2's fixture fakes) inside run_query."""
    pytest.importorskip("biorag.forward.forward")
    p2 = pytest.importorskip("tests.fakes")  # Person 2's shared fakes
    import pandas as pd

    from biorag.forward import backend as backend_mod
    from biorag.forward import linker as linker_mod
    from biorag.pipeline.run_query import run_query

    monkeypatch.setenv("BIORAG_DATA", str(tmp_path))
    monkeypatch.setenv("BIORAG_LLM_MODEL", "mock")
    fakes.install(monkeypatch, sys.modules, forward=False)
    concepts = tmp_path / "concepts.parquet"
    pd.DataFrame(p2.CONCEPTS, columns=["concept_id", "preferred_name", "synonyms", "semantic_type"]
                 ).to_parquet(concepts)
    enc = p2.TrigramEncoder()
    linker_mod.set_linker(linker_mod.Linker(linker_mod.build_index(concepts, enc), enc, p2.RegexSpans(), 0.7))
    backend = p2.FakeBackend()
    backend_mod.set_backend(backend)
    import biorag.data.corpus as corpus
    monkeypatch.setattr(corpus, "get", backend.get_doc)
    try:
        cost.reset()
        cfg = config.load(overrides={"exp_id": "int", "verifier": verifier,
                                     "kg": {"population": "none"},
                                     "forward": {"strategy": strategy, "k": 5}})
        kg = p2.FakeKGStore.fixture()
        rec = run_query(QUESTION, kg, cfg)
    finally:
        linker_mod.set_linker(None)
        backend_mod.set_backend(None)
        llm.set_mock(None)

    assert len(rec.hits) == 5 and len({h.doc_id for h in rec.hits}) == 5
    assert rec.cost["gpu_s"] > 0 and rec.cost["llm_calls"] > 0
    assert "diabetic nephropathy" in rec.answer  # the mock answers from the forward context
    assert rec.claim_labels and all(lab.label in {"graph", "passage", "unsupported"}
                                    for lab in rec.claim_labels)


def _fixture_env(tmp_path, monkeypatch, **cfg):
    """Point the harness at tests/fixtures (data + 3-question bench) with the mock LLM."""
    from pathlib import Path

    import yaml

    fixtures = Path(__file__).resolve().parents[1] / "fixtures"
    monkeypatch.setenv("BIORAG_DATA", str(fixtures))
    monkeypatch.setenv("BIORAG_RUNS", str(tmp_path / "runs"))
    monkeypatch.setenv("BIORAG_LLM_MODEL", "mock")
    monkeypatch.setenv("BIORAG_LLM_CACHE", "0")
    from biorag.data import corpus, retrieval
    corpus.reset()
    retrieval.reset()
    path = tmp_path / f"{cfg['exp_id']}.yaml"
    path.write_text(yaml.safe_dump({"bench": {"dir": str(fixtures / "bench"), "stream": "clustered"}, **cfg}))
    cost.reset()
    return path


@pytest.mark.models
@pytest.mark.parametrize("strategy", ["naive", "ppr"])
def test_done_checklist_fixture_run(tmp_path, monkeypatch, strategy):
    """Spec checklist: the harness finishes on the shared fixture with every real module
    (SapBERT/scispaCy linker, MedCPT, KGStore, extractor, verifier, metrics; mock LLM) and
    writes one RunRecord per question with non-zero cost."""
    import json

    from biorag.forward import backend as backend_mod
    from biorag.forward import linker as linker_mod
    from biorag.pipeline import run as run_mod

    linker_mod.set_linker(None)
    backend_mod.set_backend(None)
    path = _fixture_env(tmp_path, monkeypatch, exp_id=f"fixture_{strategy}", forward={"strategy": strategy, "k": 5})
    try:
        assert run_mod.main([str(path)]) == 0
    finally:
        linker_mod.set_linker(None)
        backend_mod.set_backend(None)
    out = run_dir(f"fixture_{strategy}")
    recs = read_records(out / "records.jsonl")
    assert [r.qid for r in recs] == ["q0001", "q0002", "q0003"]
    assert all(len(r.hits) == 5 for r in recs)
    assert all(sum(r.cost.values()) > 0 for r in recs)
    assert set(json.loads((out / "metrics.json").read_text())) >= {"recall@10", "answer_acc"}
    assert (out / "kg_final.parquet").exists()


@pytest.mark.parametrize("mode", ["none", "bm25", "fusion"])
def test_baselines_on_fixture(tmp_path, monkeypatch, mode):
    import json

    import numpy as np

    from biorag.data import retrieval
    from biorag.forward import backend as backend_mod
    from biorag.pipeline import run as run_mod

    backend_mod.set_backend(None)
    path = _fixture_env(tmp_path, monkeypatch, exp_id=f"base_{mode}", retrieval={"mode": mode})
    emb = np.load(Path(__file__).resolve().parents[1] / "fixtures" / "dense.npy")
    retrieval.set_query_encoder(lambda text: emb[len(text) % len(emb)])  # no MedCPT download in fast tests
    try:
        assert run_mod.main([str(path)]) == 0
    finally:
        backend_mod.set_backend(None)
        retrieval.set_query_encoder(None)
    out = run_dir(f"base_{mode}")
    recs = read_records(out / "records.jsonl")
    assert len(recs) == 3 and all(r.cost["llm_calls"] > 0 for r in recs)
    assert all(len(r.hits) == (0 if mode == "none" else 10) for r in recs)
    metrics = json.loads((out / "metrics.json").read_text())
    assert (metrics["recall@10"] == 0.0) if mode == "none" else (metrics["recall@10"] > 0.5)
