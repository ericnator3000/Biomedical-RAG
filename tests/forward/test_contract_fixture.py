"""Person 2 contract tests (spec Done checklist) on the shared fixture with the real models:
SapBERT + scispaCy linker, MedCPT query encoder, Person 1's retrieval/corpus, Person 3's KGStore."""
from pathlib import Path

import pandas as pd
import pytest

from biorag.common import config
from biorag.data import corpus, retrieval
from biorag.forward import backend as backend_mod
from biorag.forward import linker as linker_mod
from biorag.forward.expansion import STRATEGIES
from biorag.forward.forward import run
from biorag.kg.store import KGStore

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
pytestmark = pytest.mark.models


@pytest.fixture(autouse=True)
def fixture_data(monkeypatch):
    monkeypatch.setenv("BIORAG_DATA", str(FIXTURES))
    for m in (corpus, retrieval):
        m.reset()
    linker_mod.set_linker(None)
    backend_mod.set_backend(None)
    yield
    linker_mod.set_linker(None)
    backend_mod.set_backend(None)
    for m in (corpus, retrieval):
        m.reset()


def test_link_returns_fixture_concepts():
    ids = set(pd.read_parquet(FIXTURES / "concepts.parquet").concept_id)
    ents = linker_mod.link("Which complication of diabetes is treated by metformin?")
    got = {e.concept_id for e in ents}
    assert got and got <= ids
    assert "UMLS:C0025598" in got  # metformin


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_forward_run_returns_k_hits(strategy):
    kg = KGStore.load("seed_kg.parquet")
    cfg = config.load(overrides={"forward": {"strategy": strategy, "k": 5}})
    fr = run("Which ACE inhibitor indicated for hypertension is also used off-label for diabetic nephropathy?",
             "q0001", kg, cfg)
    assert len(fr.hits) == 5 and len({h.doc_id for h in fr.hits}) == 5
    assert all(corpus.get(h.doc_id) for h in fr.hits)
    assert fr.entities and fr.paths and "Passages:" in fr.context
