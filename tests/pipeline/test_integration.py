"""Person 5 integration tests: the pipeline against other people's real modules.

Each test skips itself until the module it needs has landed, so it starts running
automatically after the corresponding merge.
"""
import sys

import pytest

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


def test_done_checklist_fixture_run(tmp_path, monkeypatch):
    """Spec checklist: `python -m biorag.pipeline.run configs/default.yaml` finishes on the
    shared fixture and writes one RunRecord per question with non-zero cost.

    Uses every real module, the Person 1 fixture in tests/fixtures/ and the mock LLM.
    Skips while any module still raises NotImplementedError.
    """
    from pathlib import Path

    from biorag.pipeline import run as run_mod

    fixtures = Path(__file__).resolve().parents[1] / "fixtures"
    if not (fixtures / "seed_kg.parquet").exists():
        pytest.skip("Person 1's tests/fixtures/seed_kg.parquet has not landed")
    monkeypatch.setenv("BIORAG_DATA", str(fixtures))
    monkeypatch.setenv("BIORAG_RUNS", str(tmp_path / "runs"))
    monkeypatch.setenv("BIORAG_LLM_MODEL", "mock")
    monkeypatch.setenv("BIORAG_LLM_CACHE", "0")
    cost.reset()
    try:
        run_mod.main([str(config.DEFAULT_PATH)])
    except NotImplementedError as e:
        pytest.skip(f"not implemented yet: {e}")
    recs = read_records(run_dir("default") / "records.jsonl")
    from biorag.eval.benchmark import load_benchmark

    assert len(recs) == len(load_benchmark())
    assert all(sum(r.cost.values()) > 0 for r in recs)
