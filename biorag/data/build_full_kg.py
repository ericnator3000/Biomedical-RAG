"""Offline full KG (spec Person 1 item 8): the ceiling run's KG, kg.population=offline.

    python -m biorag.data.build_full_kg [--bench bench] [--random 10000] [--k 10] [--workers 8]

Runs Person 3's extract(doc) over a capped document set and adds every triple to the seed KG:
    - the top --k BM25 and top --k dense hits of every benchmark question (what any KG run
      could retrieve for the questions), and
    - --random docs sampled uniformly with corpus.sample(n, seed=cfg.seed).
Extracting from all 271k corpus rows would cost far more for little benefit to the benchmark.
LLM calls run in a thread pool; entity normalisation (SapBERT on the GPU) is serialised.
Every call is logged under qid "offline_build"; the LLM disk cache makes reruns cheap.
Writes $BIORAG_DATA/full_kg.parquet and full_kg_docs.json (the doc IDs used).

--docs FILE replaces that document set with the IDs in FILE (a JSON list, or the keys of a JSON object such as
data_recent/recent_docs.json); --out-name changes the output file (kg.offline_path in a config). Post-cutoff
offline KG (seed KG + every recent paper):
    BIORAG_DATA=data_recent BIORAG_SHARED=data_local python -m biorag.data.build_full_kg \
        --docs data_recent/recent_docs.json --out-name full_kg_recent.parquet
That is ~$0.0008/paper with GPT-6 Luna (~$30 for 36.5k papers), so run_recent.sh builds it from a recent-paper
subset that matches what a full build would give the benchmark: every question's gold docs and top --k search hits
that are recent, plus --random other recent papers as distractors (--pool restricts to recent_docs.json).
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from biorag.common import config, cost, llm
from biorag.common.paths import data_dir

QID = "offline_build"


def doc_set(bench_dir: str, k: int, n_random: int, seed: int, pool: list[str] | None = None,
            gold: bool = False) -> list[str]:
    """Search hits of every question (+ gold docs if gold) + n_random random docs; only docs in pool if given."""
    import random

    from biorag.data import corpus, retrieval
    from biorag.eval.benchmark import read_questions

    allowed = set(pool) if pool is not None else None
    ok = (lambda d: d in allowed) if allowed is not None else (lambda d: True)
    ids: dict[str, None] = {}
    for q in read_questions(bench_dir):
        hits = [h.doc_id for h in retrieval.bm25_search(q.question, k) + retrieval.dense_search(q.question, k)]
        for d in (list(q.gold_doc_ids) if gold else []) + hits:
            if ok(d):
                ids[d] = None
    if pool is None:
        sample = [d.doc_id for d in corpus.sample(n_random, seed)]
    else:
        rest = sorted(set(pool) - set(ids))
        sample = random.Random(seed).sample(rest, min(n_random, len(rest)))
    for d in sample:
        ids[d] = None
    return list(ids)


def main(argv=None) -> None:
    from biorag.data import corpus
    from biorag.forward.linker import get_linker
    from biorag.kg import extractor
    from biorag.kg.store import KGStore

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--bench", default="bench")
    ap.add_argument("--random", type=int, default=10000)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="only the first N docs (smoke test)")
    ap.add_argument("--docs", default=None, help="JSON list/object of doc IDs to extract from instead")
    ap.add_argument("--pool", default=None,
                    help="with --bench: keep only docs in this JSON list/object (e.g. recent_docs.json), "
                         "add every question's gold docs, and draw --random from the pool")
    ap.add_argument("--out-name", default="full_kg.parquet", help="output file name in $BIORAG_DATA")
    a = ap.parse_args(argv)
    cfg = config.load(a.config)
    llm.configure(cfg)
    get_linker(cfg)  # load SapBERT once, before the threads start

    out = Path(data_dir())
    if a.docs:
        docs = list(json.loads(Path(a.docs).read_text(encoding="utf-8")))[: a.limit]
    else:
        pool = list(json.loads(Path(a.pool).read_text(encoding="utf-8"))) if a.pool else None
        docs = doc_set(a.bench, a.k, a.random, int(cfg.seed), pool, gold=bool(a.pool))[: a.limit]
    stem = Path(a.out_name).stem
    (out / f"{stem}_docs.json").write_text(json.dumps(docs), encoding="utf-8")
    print(f"{len(docs)} docs; extractor PROMPT_VERSION={extractor.PROMPT_VERSION}", flush=True)

    lock = threading.Lock()
    normalize = extractor._normalize
    extractor._normalize = lambda names: _locked(lock, normalize, names)

    kg = KGStore.load(cfg.kg.seed_path).configure(cfg)
    counts = {"added": 0, "corroborated": 0, "promoted": 0}
    failed, t0 = 0, time.time()
    with ThreadPoolExecutor(a.workers) as pool:
        futures = {pool.submit(extractor.extract, corpus.get(d), None): d for d in docs}
        for i, f in enumerate(as_completed(futures), 1):
            try:
                triples = f.result()
            except llm.BudgetExhausted:  # every later call would fail too: stop without saving a partial KG
                pool.shutdown(wait=False, cancel_futures=True)
                raise
            except Exception as e:  # one bad document must not sink the build
                failed += 1
                print(f"  {futures[f]}: {type(e).__name__}: {e}", flush=True)
                continue
            for t in triples:
                counts[kg.add(t)] += 1
            if i % 500 == 0 or i == len(docs):
                c = cost.for_query(QID)
                print(f"  {i}/{len(docs)} docs  {counts}  tokens in/out {c['tokens_in']}/{c['tokens_out']}  "
                      f"{time.time() - t0:.0f}s", flush=True)
    extractor._normalize = normalize
    kg.save(str(out / a.out_name))
    cost.dump(out / f"{stem}_cost.json")
    print(f"{a.out_name}: {kg.size()}  ({failed} docs failed)")


def _locked(lock, fn, arg):
    with lock:
        return fn(arg)


if __name__ == "__main__":
    main()
