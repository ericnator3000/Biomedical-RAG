"""Retrieval and answer metrics for one run (contract C13). Owned by Person 4.

    score_run(exp_id)  one row per question, in stream order
    evaluate(exp_id)   the mean of each metric

Reads only RunRecord fields plus the run's own config.yaml (benchmark directory, judge model), so it works
on any run whatever produced it. Hits are collapsed to articles (first occurrence kept) and ranked by list
position, not Hit.score: fused and backfilled hits carry scores on different scales, but the list is the ranking.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import ranx

from biorag.common import config
from biorag.common.records import read_records
from biorag.common.schema import Hit, article_id
from biorag.eval.benchmark import build_qrels, read_questions
from biorag.eval.judge import is_correct

RUNS_DIR = None  # None: $BIORAG_RUNS (default ./runs), the directory the harness writes to
K = 10
METRICS = ("recall@5", "recall@10", "ndcg@10", "all_hops_recall@10", "answer_acc")


def _articles(hits: list[Hit]) -> list[str]:
    return list(dict.fromkeys(article_id(h.doc_id) for h in hits))


def score_run(exp_id: str, runs_dir: str | Path | None = RUNS_DIR) -> pd.DataFrame:
    """Per-question metrics plus the cost and KG-size columns that over_time.csv accumulates."""
    from biorag.common.paths import runs_dir as default_runs_dir

    run_dir = Path(runs_dir if runs_dir is not None else default_runs_dir()) / exp_id
    cfg = config.load(run_dir / "config.yaml")
    records = read_records(run_dir / "records.jsonl")
    questions = {q.qid: q for q in read_questions(cfg.bench.dir)}
    gold = build_qrels(questions[r.qid] for r in records)
    ranked = {r.qid: _articles(r.hits) for r in records}

    qrels = ranx.Qrels(gold)
    ranx_metrics = [m for m in METRICS if m.startswith(("recall", "ndcg"))]
    run_dict = {qid: {a: len(arts) - i for i, a in enumerate(arts)} for qid, arts in ranked.items() if arts}
    if run_dict:
        scores = ranx.evaluate(qrels, ranx.Run(run_dict), ranx_metrics, return_mean=False, make_comparable=True)
        frame = pd.DataFrame(scores, index=qrels.get_query_ids()).loc[list(ranked)]
    else:  # no question has hits (the no-retrieval baseline): every retrieval metric is 0
        frame = pd.DataFrame(0.0, index=list(ranked), columns=ranx_metrics)

    frame["all_hops_recall@10"] = [float(gold[qid].keys() <= set(ranked[qid][:K])) for qid in ranked]
    frame["answer_acc"] = [float(is_correct(questions[r.qid], r.answer, cfg)) for r in records]
    frame["stream_idx"] = [r.stream_idx for r in records]
    frame["tokens"] = [r.cost["tokens_in"] + r.cost["tokens_out"] for r in records]
    frame["gpu_s"] = [r.cost["gpu_s"] for r in records]
    frame["kg_trusted"] = [r.kg_size.get("trusted", 0) for r in records]
    frame["kg_learned"] = [r.kg_size.get("learned", 0) for r in records]
    return frame.sort_values("stream_idx")


def evaluate(exp_id: str, runs_dir: str | Path | None = RUNS_DIR) -> dict[str, float]:
    return score_run(exp_id, runs_dir)[list(METRICS)].mean().to_dict()
