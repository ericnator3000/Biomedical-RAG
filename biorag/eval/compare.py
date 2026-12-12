"""Paired comparison of two runs on the same questions: is the difference real?

    python -m biorag.eval.compare A B [--runs runs] [--b-suffix _r2] [--out results]

For answer accuracy (0/1 per question) it reports the questions B fixed and broke relative to A and the
exact two-sided McNemar p-value over those discordant pairs. For accuracy and every retrieval metric it
reports the mean difference B - A with a paired bootstrap 95% CI (questions resampled together).
--b-suffix keeps only B's questions whose qid ends with the suffix and strips it, to compare the second
pass of a *_twice run with the first pass of another run.

On 80 questions, 4 fixed vs 7 broken gives p = 0.55: no evidence of a difference either way.

Repeat runs (the same configs rerun with $BIORAG_LLM_SALT, each in its own runs directory):
    python -m biorag.eval.compare A B --runs runs/recent --reps runs/recent_rep2 runs/recent_rep3
averages each question's scores over the repeats first. Accuracy is then a fraction per question, so instead of
McNemar it reports an exact sign test over the questions whose mean accuracy differs (B higher vs A higher), plus
the bootstrap CIs, and the per-repeat accuracies.
"""
from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

from biorag.eval.metrics import RUNS_DIR, score_run

COLUMNS = ["answer_acc", "recall@10", "all_hops_recall@10"]


def mcnemar_exact(fixed: int, broken: int) -> float:
    """Two-sided exact McNemar test: binomial(fixed + broken, 0.5) on the discordant pairs."""
    n = fixed + broken
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(fixed, broken) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def bootstrap_ci(diff: np.ndarray, n_boot: int = 10_000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
    """Percentile CI of the mean of per-question paired differences."""
    if len(diff) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), size=(n_boot, len(diff)))].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(lo), float(hi)


def paired(a: pd.DataFrame, b: pd.DataFrame, columns=COLUMNS, n_boot: int = 10_000, seed: int = 0) -> dict:
    """Compare two per-question frames (index = qid) on their shared questions."""
    shared = a.index.intersection(b.index)
    a, b = a.loc[shared], b.loc[shared]
    out: dict = {"n": int(len(shared))}
    if "answer_acc" in a and "answer_acc" in b:
        acc_a, acc_b = a["answer_acc"].astype(bool), b["answer_acc"].astype(bool)
        fixed, broken = int((~acc_a & acc_b).sum()), int((acc_a & ~acc_b).sum())
        out.update(correct_a=int(acc_a.sum()), correct_b=int(acc_b.sum()), fixed=fixed, broken=broken,
                   mcnemar_p=mcnemar_exact(fixed, broken),
                   fixed_qids=sorted(shared[~acc_a & acc_b]), broken_qids=sorted(shared[acc_a & ~acc_b]))
    for col in columns:
        if col in a and col in b:
            d = (b[col] - a[col]).to_numpy(dtype=float)
            lo, hi = bootstrap_ci(d, n_boot, seed)
            out[col] = {"a": float(a[col].mean()), "b": float(b[col].mean()), "diff": float(d.mean()),
                        "ci95": [lo, hi]}
    return out


def _load(exp_id: str, runs_dir, suffix: str | None = None) -> pd.DataFrame:
    frame = score_run(exp_id, runs_dir)
    if suffix:
        frame = frame[frame.index.str.endswith(suffix)]
        frame.index = frame.index.str[: -len(suffix)]
    else:  # a *_twice run compared without a suffix: use its first pass
        frame = frame[~frame.index.str.endswith("_r2")]
    return frame


def compare(a: str, b: str, runs_dir=RUNS_DIR, b_suffix: str | None = None, n_boot: int = 10_000,
            reps: list | None = None) -> dict:
    name = {"a": a, "b": b + (f" ({b_suffix} pass)" if b_suffix else "")}
    if not reps:
        return {**name, **paired(_load(a, runs_dir), _load(b, runs_dir, b_suffix), n_boot=n_boot)}
    dirs = [runs_dir, *reps]
    fa = [_load(a, d) for d in dirs]
    fb = [_load(b, d, b_suffix) for d in dirs]
    mean_a = pd.concat(fa).groupby(level=0).mean()
    mean_b = pd.concat(fb).groupby(level=0).mean()
    res = paired(mean_a, mean_b, n_boot=n_boot)
    for k in ("correct_a", "correct_b", "fixed", "broken", "mcnemar_p", "fixed_qids", "broken_qids"):
        res.pop(k, None)
    shared = mean_a.index.intersection(mean_b.index)
    d = mean_b.loc[shared, "answer_acc"] - mean_a.loc[shared, "answer_acc"]
    up, down = int((d > 1e-9).sum()), int((d < -1e-9).sum())
    res.update(reps=len(dirs), b_higher=up, a_higher=down, sign_test_p=mcnemar_exact(up, down),
               acc_per_rep={"a": [float(f["answer_acc"].mean()) for f in fa],
                            "b": [float(f["answer_acc"].mean()) for f in fb]})
    return {**name, **res}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--runs", default=None, help="runs directory (default $BIORAG_RUNS or runs/)")
    ap.add_argument("--b-suffix", default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--reps", nargs="*", default=None, help="more runs directories holding repeats of A and B")
    args = ap.parse_args(argv)
    res = compare(args.a, args.b, args.runs, args.b_suffix, reps=args.reps)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"compare_{args.a}_vs_{args.b}{args.b_suffix or ''}{'_reps' if args.reps else ''}.json"
    (out / name).write_text(json.dumps(res, indent=1), encoding="utf-8")
    if "answer_acc" in res:
        print(f"{res['a']} -> {res['b']}: n={res['n']} correct {res['correct_a']} -> {res['correct_b']}, "
              f"fixed {res['fixed']}, broke {res['broken']}, McNemar p={res['mcnemar_p']:.3f}")
    if "sign_test_p" in res:
        print(f"{res['a']} -> {res['b']}: n={res['n']} x {res['reps']} repeats, per-repeat acc "
              f"{['%.3f' % x for x in res['acc_per_rep']['a']]} -> {['%.3f' % x for x in res['acc_per_rep']['b']]}, "
              f"B higher on {res['b_higher']} / A higher on {res['a_higher']} questions, sign test p={res['sign_test_p']:.4f}")
    for col in COLUMNS:
        if col in res:
            r = res[col]
            print(f"  {col:20s} {r['a']:.3f} -> {r['b']:.3f}  diff {r['diff']:+.3f}  95% CI [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]")
    print(out / name)


if __name__ == "__main__":
    main()
