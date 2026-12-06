import pandas as pd
import pytest
import yaml

from biorag.common.records import read_records, write_records
from biorag.common.schema import ClaimLabel, Hit, Question, RunRecord, Triple
from biorag.eval import metrics
from biorag.eval.benchmark import write_questions
from biorag.eval.tables import build_tables

# (qid, stream_idx, gold, hit doc_ids, answer). Stream order differs from qid order on purpose.
CASES = [
    ("q0002", 0, ["PMID:1", "PMID:2"], ["PMID:9", "PMID:1", "PMID:8", "PMID:2"], "right"),  # gold at ranks 2, 4
    ("q0001", 1, ["PMC3", "PMID:4"], ["PMC3#p0", "PMC3#p1", "PMC3#p2", "PMID:4"], "wrong"),  # chunks collapse
    ("q0003", 2, ["PMID:5", "PMID:6"], ["PMID:5", "PMID:7"], "right"),  # finds one of two gold articles
    ("q0004", 3, ["PMID:5"], [], "wrong"),  # no retrieval
]


@pytest.fixture
def run(tmp_path, monkeypatch):
    bench, run_dir = tmp_path / "bench", tmp_path / "runs" / "exp"
    write_questions([Question(qid, f"question {qid}", "right", [], gold, [], "t", idx)
                     for qid, idx, gold, _, _ in CASES], bench)
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump({"bench": {"dir": str(bench)}}))
    cost = {"tokens_in": 10, "tokens_out": 5, "gpu_s": 0.5, "llm_calls": 1}
    write_records(run_dir / "records.jsonl", [
        # scores rise down the list, so only list position can give the right ranking
        RunRecord(qid, idx, "exp", "h", [Hit(d, 0.1 * (i + 1), "dense") for i, d in enumerate(docs)],
                  answer, [], {"trusted": idx, "learned": 2 * idx}, cost)
        for qid, idx, _, docs, answer in CASES])
    monkeypatch.setattr(metrics, "is_correct", lambda q, answer, cfg: answer == q.answer)
    return tmp_path / "runs"


def test_evaluate(run):
    got = metrics.evaluate("exp", run)
    assert got["recall@5"] == pytest.approx(0.625)
    assert got["recall@10"] == pytest.approx(0.625)
    assert got["ndcg@10"] == pytest.approx(0.566017, rel=1e-4)
    assert got["all_hops_recall@10"] == pytest.approx(0.5)
    assert got["answer_acc"] == pytest.approx(0.5)


def test_score_run_rows_follow_stream_order(run):
    frame = metrics.score_run("exp", run)
    assert list(frame.index) == ["q0002", "q0001", "q0003", "q0004"]
    assert frame.loc["q0001", "ndcg@10"] == 1.0  # not dragged down by the repeated chunks of PMC3


def test_records_roundtrip(tmp_path):
    labels = [ClaimLabel("a treats b", Triple("UMLS:C1", "indication", "UMLS:C2", ["PMID:1"]), "graph"),
              ClaimLabel("c", None, "unsupported")]
    record = RunRecord("q0001", 0, "exp", "h", [Hit("PMID:1", 0.5, "dense")], "answer", labels,
                       {"trusted": 1, "learned": 0}, {"tokens_in": 1})
    write_records(tmp_path / "records.jsonl", [record])
    assert read_records(tmp_path / "records.jsonl") == [record]


def test_build_tables(run, tmp_path):
    build_tables(["exp"], run, tmp_path / "results")
    over_time = pd.read_csv(tmp_path / "results" / "over_time.csv")
    assert over_time["cost_tokens_cum"].tolist() == [15, 30, 45, 60]
    assert over_time["recall10_cum"].iloc[-1] == pytest.approx(0.625)
    summary = pd.read_csv(tmp_path / "results" / "summary.csv")
    assert set(summary["metric"]) == {f"{m}{s}" for m in metrics.METRICS for s in ("", "_ci_lo", "_ci_hi")}
