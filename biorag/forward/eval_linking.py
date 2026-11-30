"""Linking recall on the benchmark, used to tune forward.link_threshold.

    python -m biorag.forward.eval_linking [--bench bench/questions.jsonl] [--dev 30]
        [--thresholds 0.6 0.65 0.7 0.75 0.8 0.85]

For each question, gold concepts are the concept IDs in Question.hop_chain (even positions;
odd positions are relations). Endpoint concepts are usually named in the question, so recall is
reported both on all chain concepts and on the first concept only. The first --dev questions (by
stream_idx) are the tuning split; pick the threshold there and report recall on the rest.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from biorag.forward.linker import get_linker

TOLERANCE = 0.02


def chain_concepts(hop_chain: list[str]) -> list[str]:
    return [x for i, x in enumerate(hop_chain) if i % 2 == 0]


def score(rows, linker, threshold: float) -> dict:
    linker.threshold = 0.0  # score once at 0 and filter per threshold below
    all_hit = all_n = first_hit = n_linked = 0
    for q, ents in rows:
        kept = {e.concept_id for e in ents if e.score >= threshold}
        gold = chain_concepts(q["hop_chain"])
        all_hit += sum(c in kept for c in gold)
        all_n += len(gold)
        first_hit += bool(gold) and gold[0] in kept
        n_linked += len(kept)
    n = max(len(rows), 1)
    return {"threshold": threshold, "recall_all": all_hit / max(all_n, 1), "recall_first": first_hit / n,
            "concepts_per_q": n_linked / n}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bench", default="bench/questions.jsonl")
    ap.add_argument("--dev", type=int, default=30)
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.6, 0.65, 0.7, 0.75, 0.8, 0.85])
    args = ap.parse_args(argv)

    qs = [json.loads(line) for line in Path(args.bench).read_text(encoding="utf-8").splitlines() if line.strip()]
    qs.sort(key=lambda q: q["stream_idx"])
    linker = get_linker()
    linker.threshold = 0.0
    rows = [(q, linker.link(q["question"])) for q in qs]
    dev, test = rows[: args.dev], rows[args.dev:]

    print(f"{'split':5s} {'thr':>5s} {'recall_all':>10s} {'recall_first':>12s} {'concepts/q':>10s}")
    results = []
    for t in sorted(args.thresholds):
        r = score(dev, linker, t)
        results.append(r)
        print(f"{'dev':5s} {t:5.2f} {r['recall_all']:10.3f} {r['recall_first']:12.3f} {r['concepts_per_q']:10.2f}")
    # Recall only falls as the threshold rises, so take the strictest threshold (fewest spurious
    # concepts, hence fewer junk paths) whose recall is within TOLERANCE of the best.
    top = max(r["recall_all"] for r in results)
    best = max((r for r in results if r["recall_all"] >= top - TOLERANCE), key=lambda r: r["threshold"])
    if test:
        r = score(test, linker, best["threshold"])
        print(f"{'test':5s} {best['threshold']:5.2f} {r['recall_all']:10.3f} {r['recall_first']:12.3f} "
              f"{r['concepts_per_q']:10.2f}")
    print(f"best dev threshold: {best['threshold']} (set forward.link_threshold in configs/default.yaml)")


if __name__ == "__main__":
    main()
