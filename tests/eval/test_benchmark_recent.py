import json

import pandas as pd

from biorag.common.schema import Question
from biorag.eval import build_benchmark_recent as br
from biorag.eval.build_benchmark import KGIndex


def _kg():
    seed = pd.DataFrame([("D", "indication_rev", "X"), ("X", "indication", "D"), ("Y", "indication", "D"),
                         ("D2", "indication_rev", "X"), ("X", "indication", "D2"),
                         ("Y", "drug_effect", "E2"), ("X", "drug_effect", "E3")],
                        columns=["head", "relation", "tail"])
    ids = ["D", "D2", "X", "Y", "E", "E2", "E3"]
    concepts = pd.DataFrame({"concept_id": ids, "preferred_name": [f"name {i}" for i in ids],
                             "synonyms": [[] for _ in ids]})
    return KGIndex(seed, concepts)


def test_candidates_need_new_pair_and_unique_answer():
    kg = _kg()
    assert br.candidates(kg, "X", "drug_effect", "E") == ["D", "D2"]  # D has more drugs indicated
    assert br.candidates(kg, "X", "drug_effect", "E3") == []          # pair already in the seed KG
    assert br.candidates(kg, "X", "drug_effect", "E2") == ["D2"]      # Y (also for D) causes E2: not unique
    assert br.candidates(kg, "Y", "drug_effect", "E") == ["D"]
    assert br.candidates(kg, "E", "drug_effect", "X") == []           # E has no indications: not a drug
    assert br.candidates(kg, None, "drug_effect", "E") == []


def test_linked_checks_every_relation_both_ways():
    kg = _kg()
    assert br.linked(kg, "X", "E3") and br.linked(kg, "E3", "X") and br.linked(kg, "D", "X")
    assert not br.linked(kg, "X", "E")


def test_find_parses_findings(monkeypatch):
    from biorag.common import llm

    reply = {"findings": [{"drug": "metformin", "kind": "adverse", "target": "lactic acidosis", "new": True},
                          {"drug": "insulin", "kind": "treats", "target": "diabetes", "new": False},
                          {"drug": "x", "kind": "unknown", "target": "y"}, {"drug": "", "kind": "treats", "target": "z"},
                          "junk"]}
    monkeypatch.setattr(llm, "complete", lambda *a, **k: json.dumps(reply))

    class Doc:
        title, text = "t", "abstract"
    assert br.find(Doc()) == [("metformin", "drug_effect", "lactic acidosis")]


def test_twice_appends_second_pass():
    qs = [Question(f"q{i}", "?", "A", [], ["PMID:1"], ["D", "indication_rev", "X", "drug_effect", "E"], "t2", i)
          for i in range(3)]
    out = br.twice(qs)
    assert [q.qid for q in out] == ["q0", "q1", "q2", "q0_r2", "q1_r2", "q2_r2"]
    assert [q.stream_idx for q in out] == list(range(6))


def test_templates_use_known_relations():
    rel = set(json.load(open("tests/fixtures/relations.json")))
    assert {r for r, _ in br.TEMPLATES.values()} <= rel


def test_parse_recent_check():
    ok = {"fact1_passage": 1, "fact2_passage": 2, "correct": True, "best": False, "new": True, "clear": True}
    assert br.parse_recent_check(json.dumps(ok)) == ok
    for bad in ({"new": False}, {"fact2_passage": 1}, {"fact1_passage": None}, {"clear": "yes"}):
        assert br.parse_recent_check(json.dumps({**ok, **bad})) is None


def test_check_retries_hop1_doc_when_only_fact1_is_missing(monkeypatch):
    ok = {"fact1_passage": 1, "fact2_passage": 2, "correct": True, "new": True, "clear": True, "best": False}
    no_fact1 = {**ok, "fact1_passage": None, "correct": False}
    verdicts = {"old1": no_fact1, "old2": ok}
    monkeypatch.setattr(br, "_verdict", lambda kg, corpus, cand: verdicts[cand["hop1_doc"]])

    class FakeSupport:
        def doc(self, a, b, exclude=()):
            return next((d for d in ("old1", "old2") if d not in exclude), None)

    cand = {"chain": ["D", "indication_rev", "X", "drug_effect", "E"], "hop1_doc": "old1", "recent_doc": "new"}
    got = br.check(None, None, cand, FakeSupport(), retries=2)
    assert got is not None and got[0]["hop1_doc"] == "old2"
    assert br.check(None, None, cand) is None                       # no retries without support
    verdicts["old1"] = {**no_fact1, "new": False}                    # fails on novelty: not fixable
    assert br.check(None, None, cand, FakeSupport(), retries=2) is None
