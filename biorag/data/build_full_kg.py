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

Incremental update (--base): new papers do not need a rebuild. Each paper's triples depend only on its text, the
extractor prompt and model, and the linker, and KGStore.add merges evidence and promotes a learned triple once
promotion_threshold distinct articles state it, independent of order. So loading an existing KG and adding only the
new papers gives the same KG as a full rebuild on old + new papers (tests/data/test_build_full_kg.py):
    BIORAG_DATA=data_recent BIORAG_SHARED=data_local python -m biorag.data.build_full_kg \
        --docs data_recent/recent_docs.json --base full_kg_recent.parquet [--out-name full_kg_recent_v2.parquet]
--docs may be the whole current list: docs already in <base stem>_docs.json are skipped, so only new papers are
extracted and linked. Docs that fail extraction are left out of the docs list and retried by the next update.
Without --out-name the base is updated in place (written to a temp file, then renamed). The update refuses a base
extracted with another PROMPT_VERSION. Rebuild in full (omit --base) when the extractor prompt, relation vocabulary
or extract model changes; a new linker index or seed KG also needs a full rebuild, though the LLM cache makes it free.
"""
from __future__ import annotations

import argparse
import json
import os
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


def docs_path(out_dir: Path, kg_name: str) -> Path:
    """The `<stem>_docs.json` that records which documents a KG file already contains."""
    return out_dir / f"{Path(kg_name).stem}_docs.json"


def check_prompt_version(kg, version: str) -> None:
    """Refuse to mix extraction prompts: an incremental update must use the base KG's prompt."""
    seen = {t.prompt_version for t in kg.triples.values() if t.source != "primekg" and t.prompt_version}
    if seen - {version}:
        raise SystemExit(f"base KG was extracted with PROMPT_VERSION {sorted(seen)}, the extractor is now "
                         f"{version!r}: a changed prompt needs a full rebuild (omit --base)")


def extract_into(kg, docs: list[str], workers: int, log=print) -> tuple[list[str], dict, int]:
    """Extract triples from every doc in a thread pool and add them to kg.

    Returns (docs that succeeded, kg.add status counts, number of failed docs). Normalisation (SapBERT) is
    serialised with a lock. llm.BudgetExhausted stops the build: the caller must not save a partial KG.
    """
    from biorag.data import corpus
    from biorag.kg import extractor

    lock = threading.Lock()
    normalize = extractor._normalize
    extractor._normalize = lambda names: _locked(lock, normalize, names)
    counts = {"added": 0, "corroborated": 0, "promoted": 0}
    done, failed, t0 = [], 0, time.time()
    try:
        with ThreadPoolExecutor(workers) as pool:
            futures = {pool.submit(extractor.extract, corpus.get(d), None): d for d in docs}
            for i, f in enumerate(as_completed(futures), 1):
                try:
                    triples = f.result()
                except llm.BudgetExhausted:  # every later call would fail too
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise
                except Exception as e:  # one bad document must not sink the build; it is retried next update
                    failed += 1
                    log(f"  {futures[f]}: {type(e).__name__}: {e}")
                    continue
                for t in triples:
                    counts[kg.add(t)] += 1
                done.append(futures[f])
                if i % 500 == 0 or i == len(docs):
                    c = cost.for_query(QID)
                    log(f"  {i}/{len(docs)} docs  {counts}  tokens in/out {c['tokens_in']}/{c['tokens_out']}  "
                        f"{time.time() - t0:.0f}s")
    finally:
        extractor._normalize = normalize
    return done, counts, failed


def save_atomic(kg, path: Path) -> None:
    """Write next to the target, then rename, so an interrupted save never corrupts an existing KG."""
    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    kg.save(str(tmp))
    os.replace(tmp, path)


def main(argv=None) -> None:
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
    ap.add_argument("--base", default=None,
                    help="incremental update: start from this KG in $BIORAG_DATA (built by this script) instead "
                         "of the seed KG, and skip the docs its <stem>_docs.json already lists")
    ap.add_argument("--out-name", default=None,
                    help="output file name in $BIORAG_DATA (default full_kg.parquet, or --base: update in place)")
    a = ap.parse_args(argv)
    cfg = config.load(a.config)
    llm.configure(cfg)

    out = Path(data_dir())
    out_name = a.out_name or a.base or "full_kg.parquet"
    if a.docs:
        docs = list(json.loads(Path(a.docs).read_text(encoding="utf-8")))
    else:
        pool = list(json.loads(Path(a.pool).read_text(encoding="utf-8"))) if a.pool else None
        docs = doc_set(a.bench, a.k, a.random, int(cfg.seed), pool, gold=bool(a.pool))

    have: list[str] = []
    if a.base:
        base_docs = docs_path(out, a.base)
        if not base_docs.exists():
            raise SystemExit(f"{base_docs} not found: --base needs the docs list written with the KG")
        have = list(json.loads(base_docs.read_text(encoding="utf-8")))
        seen = set(have)
        docs = [d for d in dict.fromkeys(docs) if d not in seen]
    docs = docs[: a.limit]
    print(f"{len(docs)} docs to extract" + (f" ({len(have)} already in {a.base})" if a.base else "")
          + f"; extractor PROMPT_VERSION={extractor.PROMPT_VERSION}", flush=True)

    t0 = time.time()
    kg = KGStore.load(a.base or cfg.kg.seed_path).configure(cfg)
    print(f"loaded {a.base or cfg.kg.seed_path}: {kg.size()} ({time.time() - t0:.0f}s)", flush=True)
    if a.base:
        check_prompt_version(kg, extractor.PROMPT_VERSION)
    if docs:
        get_linker(cfg)  # load SapBERT once, before the threads start
    done, counts, failed = extract_into(kg, docs, a.workers, log=lambda m: print(m, flush=True))

    save_atomic(kg, out / out_name)
    docs_path(out, out_name).write_text(json.dumps(have + done), encoding="utf-8")
    stem = Path(out_name).stem
    tag = "_update_" + time.strftime("%Y%m%d-%H%M%S") if a.base else ""
    cost.dump(out / f"{stem}{tag}_cost.json")
    print(f"{out_name}: {kg.size()}  {counts}  ({len(done)} docs added, {failed} failed; failed docs are "
          f"retried by the next --base update)")


def _locked(lock, fn, arg):
    with lock:
        return fn(arg)


if __name__ == "__main__":
    main()
