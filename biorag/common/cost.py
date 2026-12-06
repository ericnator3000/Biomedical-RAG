"""Per-query cost tracking. Owned by Person 5.

Spec API:
    cost.log(qid, role, tokens_in=0, tokens_out=0, gpu_s=0.0, llm_calls=0)
    with cost.timer(qid, role): ...          # adds wall-clock seconds to gpu_s
    cost.for_query(qid) -> {"tokens_in", "tokens_out", "gpu_s", "llm_calls"}

Extras (additive):
    cost.by_role(qid)  -> {role: {...same four fields...}}
    cost.total()       -> the four fields summed over every qid
    cost.dump(path) / cost.load(path)   persist totals (e.g. the "offline_build" qid)
    cost.reset()

Every qid is tracked separately, including the pseudo-qids "offline_build" (full-KG
and random-population builds) and None (calls made outside any query).
Thread-safe: logs from worker threads are merged under a lock.
"""
from __future__ import annotations

import json
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

FIELDS = ("tokens_in", "tokens_out", "gpu_s", "llm_calls")

_lock = threading.Lock()
# qid -> role -> field -> value
_totals: dict = defaultdict(lambda: defaultdict(lambda: dict.fromkeys(FIELDS, 0)))


def _zero() -> dict:
    return {"tokens_in": 0, "tokens_out": 0, "gpu_s": 0.0, "llm_calls": 0}


def log(qid, role, tokens_in=0, tokens_out=0, gpu_s=0.0, llm_calls=0) -> None:
    with _lock:
        t = _totals[qid][role]
        t["tokens_in"] += int(tokens_in)
        t["tokens_out"] += int(tokens_out)
        t["gpu_s"] += float(gpu_s)
        t["llm_calls"] += int(llm_calls)


@contextmanager
def timer(qid, role):
    """Record the block's wall-clock seconds as gpu_s (GPU work is synchronous here)."""
    start = time.perf_counter()
    try:
        yield
    finally:
        log(qid, role, gpu_s=time.perf_counter() - start)


def _sum(rows) -> dict:
    out = _zero()
    for r in rows:
        for k in FIELDS:
            out[k] += r[k]
    out["gpu_s"] = float(out["gpu_s"])
    return out


def for_query(qid) -> dict:
    with _lock:
        return _sum(_totals[qid].values()) if qid in _totals else _zero()


def by_role(qid) -> dict:
    with _lock:
        return {role: dict(v) for role, v in _totals.get(qid, {}).items()}


def total() -> dict:
    with _lock:
        return _sum(v for roles in _totals.values() for v in roles.values())


def reset() -> None:
    with _lock:
        _totals.clear()


def dump(path) -> None:
    """Write {qid: {role: {...}}} as JSON. The None qid is stored as "null"."""
    with _lock:
        data = {("null" if q is None else q): {r: dict(v) for r, v in roles.items()}
                for q, roles in _totals.items()}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")


def load(path) -> None:
    """Add the totals stored at `path` (from dump) to the current totals."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for q, roles in data.items():
        for role, v in roles.items():
            log(None if q == "null" else q, role, **{k: v.get(k, 0) for k in FIELDS})
