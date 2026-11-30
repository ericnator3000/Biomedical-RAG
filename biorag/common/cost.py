"""Per-query cost tracking. STUB: owned by Person 5 (schema by Person 3); replace freely.

Signatures match the spec so other modules can call them today.
"""
from __future__ import annotations

import time
from collections import defaultdict
from contextlib import contextmanager

_FIELDS = ("tokens_in", "tokens_out", "gpu_s", "llm_calls")
_totals: dict[str, dict[str, float]] = defaultdict(lambda: {k: 0 for k in _FIELDS})


def log(qid, role, tokens_in=0, tokens_out=0, gpu_s=0.0, llm_calls=0) -> None:
    t = _totals[qid]
    t["tokens_in"] += tokens_in
    t["tokens_out"] += tokens_out
    t["gpu_s"] += gpu_s
    t["llm_calls"] += llm_calls


@contextmanager
def timer(qid, role):
    start = time.perf_counter()
    try:
        yield
    finally:
        log(qid, role, gpu_s=time.perf_counter() - start)


def for_query(qid) -> dict:
    return dict(_totals[qid])


def reset() -> None:
    _totals.clear()
