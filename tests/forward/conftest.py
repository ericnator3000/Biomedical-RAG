import pandas as pd
import pytest

from biorag.common import config, cost
from biorag.forward import backend as backend_mod
from biorag.forward import linker as linker_mod
from tests.fakes import CONCEPTS, FakeBackend, FakeKGStore, RegexSpans, TrigramEncoder


@pytest.fixture
def concepts_path(tmp_path):
    p = tmp_path / "concepts.parquet"
    pd.DataFrame(CONCEPTS, columns=["concept_id", "preferred_name", "synonyms", "semantic_type"]).to_parquet(p)
    return p


@pytest.fixture
def linker(concepts_path):
    enc = TrigramEncoder()
    idx = linker_mod.build_index(concepts_path, enc)
    lk = linker_mod.Linker(idx, enc, RegexSpans(), threshold=0.7)
    linker_mod.set_linker(lk)
    yield lk
    linker_mod.set_linker(None)


@pytest.fixture
def backend():
    b = FakeBackend()
    backend_mod.set_backend(b)
    yield b
    backend_mod.set_backend(None)


@pytest.fixture
def kg():
    return FakeKGStore.fixture()


@pytest.fixture
def cfg():
    cost.reset()
    return config.load(overrides={"forward": {"k": 5}})
