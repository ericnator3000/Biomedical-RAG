"""Results tables for the report (contract C14). Owned by Person 4.

    results/summary.csv    exp_id, metric, value          each metric's mean plus 95% bootstrap CI bounds
    results/over_time.csv  exp_id, stream_idx, answer_acc_cum, recall10_cum, cost_tokens_cum, gpu_s_cum,
                           kg_trusted, kg_learned         the quality-over-time and cost curves

    python -m biorag.eval.tables exp_id [exp_id ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from biorag.eval.metrics import METRICS, RUNS_DIR, score_run

RESULTS_DIR = Path("results")
N_BOOTSTRAP = 1000
SEED = 0


def _bootstrap_ci(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    means = rng.choice(values, size=(N_BOOTSTRAP, len(values))).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def build_tables(exp_ids: list[str], runs_dir: str | Path | None = RUNS_DIR,
                 results_dir: str | Path = RESULTS_DIR) -> None:
    summary, over_time = [], []
    for exp_id in exp_ids:
        frame = score_run(exp_id, runs_dir)
        rng = np.random.default_rng(SEED)
        for metric in METRICS:
            lo, hi = _bootstrap_ci(frame[metric].to_numpy(), rng)
            summary += [(exp_id, metric, frame[metric].mean()),
                        (exp_id, f"{metric}_ci_lo", lo), (exp_id, f"{metric}_ci_hi", hi)]
        over_time.append(pd.DataFrame({
            "exp_id": exp_id,
            "stream_idx": frame["stream_idx"],
            "answer_acc_cum": frame["answer_acc"].expanding().mean(),
            "recall10_cum": frame["recall@10"].expanding().mean(),
            "cost_tokens_cum": frame["tokens"].cumsum(),
            "gpu_s_cum": frame["gpu_s"].cumsum(),
            "kg_trusted": frame["kg_trusted"],
            "kg_learned": frame["kg_learned"],
        }))
    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary, columns=["exp_id", "metric", "value"]).to_csv(out / "summary.csv", index=False)
    pd.concat(over_time).to_csv(out / "over_time.csv", index=False)


if __name__ == "__main__":
    build_tables(sys.argv[1:])
