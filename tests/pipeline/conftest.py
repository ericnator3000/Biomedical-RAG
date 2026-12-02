import sys

import pytest

from biorag.common import config, cost, llm
from tests.pipeline import fakes


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Fakes installed, mock LLM for every role, data and runs under tmp_path."""
    monkeypatch.setenv("BIORAG_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("BIORAG_RUNS", str(tmp_path / "runs"))
    monkeypatch.setenv("BIORAG_LLM_MODEL", "mock")
    fakes.install(monkeypatch, sys.modules)
    cost.reset()
    yield tmp_path
    llm.set_mock(None)
    llm.configure(None)


@pytest.fixture
def make_cfg(tmp_path):
    def make(**over):
        over.setdefault("exp_id", "t")
        over.setdefault("verifier", "none")
        return config.load(overrides=over)
    return make
