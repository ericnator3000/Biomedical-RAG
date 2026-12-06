"""Person 5: LLM-judge and naive verifiers, on fakes."""
import pytest

from biorag.common import config, cost
from biorag.common.records import read_records
from biorag.common.schema import Hit, Triple
from biorag.pipeline import run as run_mod
from biorag.verify import run_verifier
from biorag.verify.llm_judge import judge_model, parse_supported, verify
from biorag.verify.naive import verify_cooccur, verify_flag_all
from tests.pipeline import fakes

# graph: in seed KG; passage: PMID:2 states it; unsupported: no hit mentions both
ANSWER = ("metformin indication type 2 diabetes; metformin side effect lactic acidosis; "
          "ibuprofen side effect acute kidney injury")
HITS = [Hit("PMID:2", 2.0, "dense"), Hit("PMID:3", 1.0, "dense"), Hit("PMID:404", 0.5, "dense")]


@pytest.fixture
def kg():
    return fakes.FakeKG(fakes.SEED)


def _labels(ls):
    return [(lab.claim, lab.label) for lab in ls]


def test_llm_judge_graph_passage_unsupported(env, kg):
    labels = verify(ANSWER, HITS, kg, "q0009")
    assert _labels(labels) == [
        ("metformin indication type 2 diabetes", "graph"),
        ("metformin side effect lactic acidosis", "passage"),
        ("ibuprofen side effect acute kidney injury", "unsupported"),
    ]
    assert labels[0].triple.layer == "trusted"  # the KG's own edge
    assert cost.by_role("q0009")["judge"]["llm_calls"] == 2  # graph claim needs no judge call


def test_llm_judge_learned_layer_counts_as_graph(env, kg):
    kg.add(Triple(fakes.ID["ibuprofen"], "side_effect", fakes.ID["acute kidney injury"],
                  ["PMID:4"], 0.6, "learned", "llm"))
    assert _labels(verify(ANSWER, HITS, kg, "q1"))[2][1] == "graph"


def test_llm_judge_no_hits_means_no_judge_call(env, kg):
    labels = verify(ANSWER, [], kg, "q2")
    assert [lab.label for lab in labels] == ["graph", "unsupported", "unsupported"]
    assert "judge" not in cost.by_role("q2")


def test_empty_answer_has_no_claims(env, kg):
    assert verify("", HITS, kg, "q3") == [] and verify_cooccur("  ", HITS, kg, "q3") == []


def test_judge_must_differ_from_answer_model(monkeypatch):
    monkeypatch.delenv("BIORAG_LLM_MODEL", raising=False)
    same = config.load(overrides={"llm": {"answer_model": "claude-x", "judge_model": "claude-x"}})
    with pytest.raises(ValueError, match="differ"):
        judge_model(same)
    ok = config.load(overrides={"llm": {"answer_model": "claude-x", "judge_model": "claude-y"}})
    assert judge_model(ok) == "claude-y"


@pytest.mark.parametrize("text,ok", [('{"supported": true, "passage": 1}', True),
                                     ('{"supported": false}', False), ("{}", False),
                                     ('{"supported": "yes"}', False), ("nonsense", False)])
def test_parse_supported(text, ok):
    assert parse_supported(text) is ok


def test_flag_all(env, kg):
    labels = verify_flag_all(ANSWER, HITS, kg, "q4")
    assert len(labels) == 3 and {lab.label for lab in labels} == {"unsupported"}


def test_cooccur(env, kg):
    # PMID:2 mentions metformin + lactic acidosis; nothing mentions T2D or ibuprofen + AKI together
    assert [lab.label for lab in verify_cooccur(ANSWER, HITS, kg, "q5")] == \
        ["unsupported", "passage", "unsupported"]


@pytest.mark.parametrize("name", ["none", "llm", "flag_all", "cooccur"])
def test_dispatch(env, kg, name):
    out = run_verifier(name, ANSWER, HITS, kg, "q6", config.load())
    assert (out == []) == (name == "none")


def test_dispatch_unknown():
    with pytest.raises(ValueError):
        run_verifier("magic", "a", [], None, "q")


@pytest.mark.parametrize("verifier", ["llm", "flag_all", "cooccur"])
def test_harness_end_to_end_with_each_verifier(env, make_cfg, verifier):
    run_mod.run_experiment(make_cfg(exp_id=f"v_{verifier}", verifier=verifier), log=lambda m: None)
    recs = read_records(env / "runs" / f"v_{verifier}" / "records.jsonl")
    assert len(recs) == len(fakes.QUESTIONS)
    assert any(r.claim_labels for r in recs)
    assert all(lab.label in {"graph", "passage", "unsupported"} for r in recs for lab in r.claim_labels)
