import json

from biorag.eval.build_benchmark_v2 import gives_away, parse_check


def test_gives_away():
    assert gives_away("Metformin", "diabetes mellitus", "type 2 diabetes mellitus")
    assert gives_away("hypertension", "Minoxidil", "portal hypertension")
    assert not gives_away("hypertension", "Minoxidil", "pericardial effusion")


def test_parse_check_needs_every_condition():
    ok = {"fact1_passage": 1, "fact2_passage": 2, "correct": True, "best": True, "clear": True}
    assert parse_check(json.dumps(ok), 2) == (0, 1)
    for bad in ({"best": False}, {"fact2_passage": None}, {"fact1_passage": 3}, {"fact1_passage": True}):
        assert parse_check(json.dumps({**ok, **bad}), 2) is None


def test_limit_answers_caps_and_renumbers():
    from biorag.common.schema import Question
    from biorag.eval.build_benchmark_v2 import limit_answers

    qs = [Question(f"q{i}", "?", "MTX", [], [], [f"D{i // 4}", "r", "X", "r", "E"], "t2", i) for i in range(12)]
    out = limit_answers(qs, per_topic=3, total=5)
    assert [q.hop_chain[0] for q in out] == ["D0"] * 3 + ["D1"] * 2
    assert [q.qid for q in out] == [f"q{i:04d}" for i in range(1, 6)] and [q.stream_idx for q in out] == list(range(5))
