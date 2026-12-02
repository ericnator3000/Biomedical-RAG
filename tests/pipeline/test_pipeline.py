"""Person 5: answer step, run_query and the experiment harness, on fakes."""
import json

import pytest
import yaml

from biorag.common import cost
from biorag.common.records import read_records
from biorag.pipeline import run as run_mod
from biorag.pipeline.answer import answer, build_prompt
from biorag.pipeline.run_query import run_query
from tests.pipeline import fakes


def test_answer_prompt_includes_context_only_when_present():
    assert "Evidence" in build_prompt("Q?", "some facts") and "some facts" in build_prompt("Q?", "some facts")
    assert "Evidence" not in build_prompt("Q?", "   ")


def test_answer_logs_answer_role(env, make_cfg):
    out = answer("What treats type 2 diabetes?", "metformin indication type 2 diabetes", "q0001", make_cfg())
    assert "metformin" in out
    assert cost.by_role("q0001")["answer"]["llm_calls"] == 1


def test_run_query_ingests_on_cache_miss_and_fills_record(env, make_cfg):
    cfg = make_cfg()
    kg = fakes.FakeKG(fakes.SEED)
    q = fakes.QUESTIONS[0]  # lisinopril / diabetic nephropathy: no seed edges -> miss
    rec = run_query(q, kg, cfg)
    assert rec.qid == q.qid and rec.stream_idx == q.stream_idx and rec.exp_id == "t"
    assert len(rec.hits) == cfg.forward.k or len(rec.hits) == len(fakes.DOCS)
    assert rec.kg_size["learned"] > 0  # ingest ran
    assert rec.cost["llm_calls"] > 0 and rec.cost["tokens_in"] > 0
    assert rec.claim_labels == []  # verifier none


def test_run_query_skips_ingest_on_cache_hit(env, make_cfg):
    kg = fakes.FakeKG(fakes.SEED)
    rec = run_query(fakes.QUESTIONS[1], kg, make_cfg())  # metformin + T2D: both in seed
    assert rec.kg_size == {"trusted": 1, "learned": 0}
    assert "extract" not in cost.by_role("q0001")


@pytest.mark.parametrize("population", ["none", "offline", "random"])
def test_run_query_never_ingests_outside_query_population(env, make_cfg, population):
    kg = fakes.FakeKG(fakes.SEED)
    run_query(fakes.QUESTIONS[0], kg, make_cfg(kg={"population": population, "random_docs": 1}))
    assert kg.size()["learned"] == 0


def test_harness_writes_records_in_stream_order(env, make_cfg):
    cfg = make_cfg(exp_id="smoke")
    metrics = run_mod.run_experiment(cfg, log=lambda m: None)
    out = env / "runs" / "smoke"
    recs = read_records(out / "records.jsonl")
    assert [r.stream_idx for r in recs] == [0, 1, 2]
    assert all(r.cost["llm_calls"] > 0 and r.config_hash == recs[0].config_hash for r in recs)
    assert yaml.safe_load((out / "config.yaml").read_text())["exp_id"] == "smoke"
    assert json.loads((out / "metrics.json").read_text()) == metrics == {"n": "smoke"}
    assert (out / "cost.json").exists()


def test_harness_kg_evolves_across_questions_and_is_fresh_per_run(env, make_cfg):
    cfg = make_cfg(exp_id="a")
    run_mod.run_experiment(cfg, log=lambda m: None)
    first = [r.kg_size for r in read_records(env / "runs" / "a" / "records.jsonl")]
    assert first[0]["learned"] <= first[-1]["learned"]
    run_mod.run_experiment(make_cfg(exp_id="b"), log=lambda m: None)
    again = [r.kg_size for r in read_records(env / "runs" / "b" / "records.jsonl")]
    assert again == first  # nothing carried over from run a


def test_harness_loads_full_kg_for_offline_and_seed_otherwise(env, make_cfg):
    assert run_mod.build_kg(make_cfg(kg={"population": "offline"})).loaded_from.endswith("full_kg.parquet")
    assert run_mod.build_kg(make_cfg()).loaded_from.endswith("seed_kg.parquet")


def test_harness_random_population_logs_offline_build_cost(env, make_cfg):
    cost.reset()
    kg = run_mod.build_kg(make_cfg(kg={"population": "random", "random_docs": 3}))
    assert sum(kg.size().values()) > len(fakes.SEED)  # grew (two articles even promote one edge)
    assert cost.for_query("offline_build")["llm_calls"] == 3


def test_harness_limit(env, make_cfg):
    run_mod.run_experiment(make_cfg(exp_id="lim"), limit=2, log=lambda m: None)
    assert len(read_records(env / "runs" / "lim" / "records.jsonl")) == 2


@pytest.mark.parametrize("mode,fn", [("none", "run_no_retrieval"), ("bm25", "run_bm25")])
def test_baseline_modes_go_through_p4(env, make_cfg, monkeypatch, mode, fn):
    import biorag.eval.baselines as baselines
    called = []
    monkeypatch.setattr(baselines, fn, lambda cfg: called.append(cfg.exp_id))
    run_mod.run_experiment(make_cfg(exp_id="base", retrieval={"mode": mode}), log=lambda m: None)
    assert called == ["base"]


def test_missing_evaluate_does_not_fail_the_run(env, make_cfg, monkeypatch):
    import biorag.eval.metrics as metrics

    def nope(exp_id):
        raise NotImplementedError
    monkeypatch.setattr(metrics, "evaluate", nope)
    assert run_mod.run_experiment(make_cfg(exp_id="ne"), log=lambda m: None) == {}


@pytest.mark.parametrize("over", [
    {"retrieval": {"mode": "dense"}}, {"forward": {"strategy": "bfs"}}, {"kg": {"population": "all"}},
    {"verifier": "gpt"}, {"forward": {"layers": ["learned", "x"]}}, {"kg": {"population": "random"}},
])
def test_validate_rejects_bad_values(make_cfg, over):
    with pytest.raises(ValueError):
        run_mod.validate(make_cfg(**over))


def test_cli_main(env, tmp_path):
    p = tmp_path / "cli.yaml"
    p.write_text("exp_id: cli\nverifier: none\n")
    assert run_mod.main([str(p), "--limit", "1"]) == 0
    assert len(read_records(env / "runs" / "cli" / "records.jsonl")) == 1
