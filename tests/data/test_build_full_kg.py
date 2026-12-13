"""Incremental offline-KG updates (build_full_kg --base) give the same KG as a full build."""
import json

import pytest

from biorag.common.schema import Triple
from biorag.data import build_full_kg as bfk
from biorag.kg import extractor
from biorag.kg.store import KGStore

V = extractor.PROMPT_VERSION
# doc -> (head, relation, tail) facts it states; X is stated by A and C, so it is promoted only once C arrives
FACTS = {
    "PMID:1": [("C1", "indication", "C2"), ("C3", "drug_effect", "C4")],
    "PMID:2": [("C5", "indication", "C6")],
    "PMID:3": [("C3", "drug_effect", "C4"), ("C7", "indication", "C8")],
    "PMID:4": [("C9", "indication", "C10")],
}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("BIORAG_DATA", str(tmp_path))
    seed = KGStore()
    seed.add(Triple("C1", "indication", "C2", layer="trusted", source="primekg"))
    seed.save(str(tmp_path / "seed_kg.parquet"))
    calls, broken = [], set()

    def extract(doc, qid):
        calls.append(doc)
        if doc in broken:
            raise RuntimeError("bad json")
        return [Triple(h, r, t, doc_ids=[doc], confidence=0.8, prompt_version=V) for h, r, t in FACTS[doc]]

    monkeypatch.setattr(extractor, "extract", extract)
    monkeypatch.setattr("biorag.data.corpus.get", lambda d: d)
    monkeypatch.setattr("biorag.forward.linker.get_linker", lambda cfg: None)
    return tmp_path, calls, broken


def run(tmp, docs, *args):
    f = tmp / f"docs_{len(list(tmp.iterdir()))}.json"
    f.write_text(json.dumps(docs))
    bfk.main(["--docs", str(f), "--workers", "2", *args])


def state(path):
    kg = KGStore.load(str(path))
    return {k: (t.layer, sorted(t.doc_ids), t.confidence) for k, t in kg.triples.items()}


def test_incremental_update_matches_full_build(env):
    tmp, calls, _ = env
    run(tmp, list(FACTS), "--out-name", "full.parquet")
    run(tmp, ["PMID:1", "PMID:2"], "--out-name", "inc.parquet")
    calls.clear()
    run(tmp, list(FACTS), "--base", "inc.parquet")  # the whole list again: only the new docs are read
    assert sorted(calls) == ["PMID:3", "PMID:4"]
    assert state(tmp / "inc.parquet") == state(tmp / "full.parquet")
    assert state(tmp / "inc.parquet")[("C3", "drug_effect", "C4")][0] == "trusted"  # promoted by the update
    assert sorted(json.loads((tmp / "inc_docs.json").read_text())) == sorted(FACTS)
    assert list(tmp.glob("inc_update_*_cost.json"))


def test_failed_docs_are_retried_by_the_next_update(env):
    tmp, calls, broken = env
    broken.add("PMID:2")
    run(tmp, ["PMID:1", "PMID:2"], "--out-name", "kg.parquet")
    assert json.loads((tmp / "kg_docs.json").read_text()) == ["PMID:1"]
    broken.clear()
    calls.clear()
    run(tmp, ["PMID:1", "PMID:2"], "--base", "kg.parquet")
    assert calls == ["PMID:2"]
    assert ("C5", "indication", "C6") in state(tmp / "kg.parquet")


def test_update_to_a_new_file_keeps_the_base(env):
    tmp, _, _ = env
    run(tmp, ["PMID:1"], "--out-name", "v1.parquet")
    before = state(tmp / "v1.parquet")
    run(tmp, ["PMID:2"], "--base", "v1.parquet", "--out-name", "v2.parquet")
    assert state(tmp / "v1.parquet") == before
    assert set(state(tmp / "v2.parquet")) == set(before) | {("C5", "indication", "C6")}
    assert sorted(json.loads((tmp / "v2_docs.json").read_text())) == ["PMID:1", "PMID:2"]


def test_update_refuses_a_changed_prompt(env, monkeypatch):
    tmp, _, _ = env
    run(tmp, ["PMID:1"], "--out-name", "kg.parquet")
    monkeypatch.setattr(extractor, "PROMPT_VERSION", "v999")
    with pytest.raises(SystemExit, match="full rebuild"):
        run(tmp, ["PMID:2"], "--base", "kg.parquet")


def test_update_needs_the_docs_list(env):
    tmp, _, _ = env
    run(tmp, ["PMID:1"], "--out-name", "kg.parquet")
    (tmp / "kg_docs.json").unlink()
    with pytest.raises(SystemExit, match="docs list"):
        run(tmp, ["PMID:2"], "--base", "kg.parquet")
