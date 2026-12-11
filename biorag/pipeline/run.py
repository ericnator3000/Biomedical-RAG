"""Experiment harness (Person 5 item 4).

    python -m biorag.pipeline.run configs/<exp_id>.yaml [--limit N]

Writes runs/<exp_id>/:
    config.yaml        the fully merged config the run used
    records.jsonl      one RunRecord per question, in stream_idx order (flushed per line)
    cost.json          cost per qid and role, incl. "offline_build" (random population)
    kg_final.parquet   KG snapshot after the last question (Person 3's layer analysis)
    metrics.json       Person 4's evaluate(exp_id)

Rules (spec): every run loads a fresh KGStore (kg.seed_path; kg.offline_path (default full_kg.parquet) for
population=offline; seed + populate_random for population=random); retrieval.mode none,
bm25 and fusion go through Person 4's baselines; questions run strictly in stream_idx order.
"""
from __future__ import annotations

import argparse
import importlib
import json
import random
import sys
import time

import numpy as np
import yaml

from biorag.common import config as config_mod
from biorag.common import cost, llm
from biorag.common.paths import data_path, run_dir
from biorag.common.records import RecordWriter

ALLOWED = {
    ("retrieval", "mode"): {"none", "bm25", "fusion", "kg"},
    ("forward", "strategy"): {"naive", "append", "rrf", "ppr"},
    ("forward", "evidence_first"): {"promoted", "all", "off"},
    ("kg", "population"): {"query", "offline", "random", "none"},
    ("verifier",): {"none", "llm", "flag_all", "cooccur"},
}
BASELINES = {"none": "run_no_retrieval", "bm25": "run_bm25", "fusion": "run_fusion"}
OFFLINE_KG = "full_kg.parquet"
OFFLINE_QID = "offline_build"


def _mod(name: str):
    return importlib.import_module(name)


def _get(cfg, keys):
    for k in keys:
        cfg = cfg[k]
    return cfg


def validate(cfg) -> None:
    for keys, allowed in ALLOWED.items():
        v = _get(cfg, keys)
        if keys == ("forward", "evidence_first") and v is False:  # YAML reads a bare `off` as false
            v = "off"
        if v not in allowed:
            raise ValueError(f"{'.'.join(keys)}={v!r}; expected one of {sorted(allowed)}")
    layers = list(cfg.forward.layers)
    if not layers or not set(layers) <= {"trusted", "learned"}:
        raise ValueError(f"forward.layers={layers!r}; expected [trusted] or [trusted, learned]")
    if cfg.kg.population == "random" and int(cfg.kg.random_docs) <= 0:
        raise ValueError("kg.population=random needs kg.random_docs > 0")


def plain(cfg) -> dict:
    """Config -> plain nested dict (for yaml.safe_dump)."""
    return json.loads(json.dumps(cfg))


def build_kg(cfg):
    """A fresh KGStore for this run; nothing carries over between runs."""
    KGStore = _mod("biorag.kg.store").KGStore
    pop = cfg.kg.population
    path = cfg.kg.get("offline_path", OFFLINE_KG) if pop == "offline" else cfg.kg.seed_path
    kg = KGStore.load(str(data_path(path)))
    if hasattr(kg, "configure"):
        kg.configure(cfg)  # this run's layers, promotion threshold, coverage rule, fan-out cap
    if pop == "random":
        _mod("biorag.kg.reverse").populate_random(kg, int(cfg.kg.random_docs), int(cfg.seed), OFFLINE_QID)
    return kg


def load_questions(limit: int | None = None, cfg=None):
    bench = _mod("biorag.eval.benchmark")
    if cfg is not None and cfg.get("bench"):
        qs = bench.load_benchmark(cfg.bench.stream, cfg.bench.dir)
    else:
        qs = bench.load_benchmark()
    qs = sorted(qs, key=lambda q: q.stream_idx)
    idx = [q.stream_idx for q in qs]
    if len(set(idx)) != len(idx):
        raise ValueError("benchmark has duplicate stream_idx values")
    return qs[:limit] if limit else qs


def _run_kg(cfg, out, limit, log) -> int:
    from biorag.pipeline.run_query import run_query

    kg = build_kg(cfg)
    questions = load_questions(limit, cfg)
    chash = config_mod.config_hash(cfg)
    log(f"KG loaded {kg.size()}; {len(questions)} questions")
    with RecordWriter(out / "records.jsonl") as w:
        for i, q in enumerate(questions, 1):
            t0 = time.perf_counter()
            rec = run_query(q, kg, cfg, exp_id=cfg.exp_id, config_hash=chash)
            w.write(rec)
            log(f"[{i}/{len(questions)}] {q.qid} labels={len(rec.claim_labels)} "
                f"kg={rec.kg_size} tokens={rec.cost['tokens_in'] + rec.cost['tokens_out']} "
                f"({time.perf_counter() - t0:.1f}s)")
    try:
        kg.save(str(out / "kg_final.parquet"))
    except NotImplementedError:
        log("KGStore.save not implemented yet; no kg_final.parquet")
    return len(questions)


def run_experiment(cfg, limit: int | None = None, log=print) -> dict:
    validate(cfg)
    exp_id = cfg.exp_id
    out = run_dir(exp_id)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(plain(cfg), sort_keys=False), encoding="utf-8")

    random.seed(int(cfg.seed))
    np.random.seed(int(cfg.seed))
    cost.reset()
    llm.configure(cfg)
    try:
        mode = cfg.retrieval.mode
        log(f"exp_id={exp_id} mode={mode} -> {out}")
        if mode in BASELINES:
            fn = getattr(_mod("biorag.eval.baselines"), BASELINES[mode])
            fn(cfg, limit=limit) if limit else fn(cfg)
        else:
            _run_kg(cfg, out, limit, log)
        cost.dump(out / "cost.json")

        try:
            metrics = _mod("biorag.eval.metrics").evaluate(exp_id)
        except NotImplementedError:
            log("evaluate() not implemented yet; skipping metrics")
            return {}
        (out / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
        log(json.dumps(metrics))
        return metrics
    finally:
        llm.configure(None)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m biorag.pipeline.run", description=__doc__.splitlines()[0])
    ap.add_argument("config", help="configs/<exp_id>.yaml (merged over configs/default.yaml)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions (smoke runs)")
    args = ap.parse_args(argv)
    cfg = config_mod.load(args.config)
    run_experiment(cfg, limit=args.limit, log=lambda m: print(m, file=sys.stderr, flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
