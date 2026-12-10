"""Baselines (spec Person 4 item 4), run by the harness for retrieval.mode none | bm25 | fusion.

    run_no_retrieval(cfg)  the answer model alone, no context
    run_bm25(cfg)          BM25 top-k passages as context, no KG
    run_fusion(cfg)        RRF of BM25 and dense (MedCPT) top-2k, cut to k; no KG. This is exactly the
                           non-graph half of forward.fuse_query, so it is the control for "does the
                           graph add anything beyond BM25 + dense?"

Each writes runs/<exp_id>/records.jsonl (one RunRecord per question, stream order) with the same
answer() call and context builder as the KG runs, so only the retrieval differs.
"""
from __future__ import annotations

from biorag.common import config as config_mod
from biorag.common import cost
from biorag.common.paths import run_dir
from biorag.common.records import RecordWriter
from biorag.common.schema import RunRecord
from biorag.eval.benchmark import load_benchmark


def _questions(cfg, limit=None):
    qs = sorted(load_benchmark(cfg.bench.stream, cfg.bench.dir), key=lambda q: q.stream_idx)
    return qs[:limit] if limit else qs


def _run(cfg, retrieve, limit=None) -> int:
    from biorag.pipeline.answer import answer

    chash = config_mod.config_hash(cfg)
    questions = _questions(cfg, limit)
    with RecordWriter(run_dir(cfg.exp_id) / "records.jsonl") as w:
        for q in questions:
            with cost.timer(q.qid, "retrieval"):
                hits, context = retrieve(q)
            ans = answer(q.question, context, q.qid, cfg)
            w.write(RunRecord(qid=q.qid, stream_idx=q.stream_idx, exp_id=cfg.exp_id, config_hash=chash,
                              hits=hits, answer=ans, claim_labels=[], kg_size={},
                              cost=cost.for_query(q.qid)))
    return len(questions)


def run_no_retrieval(cfg, limit=None) -> None:
    _run(cfg, lambda q: ([], ""), limit)


def run_bm25(cfg, limit=None) -> None:
    from biorag.forward.backend import get_backend
    from biorag.forward.expansion import build_context

    backend = get_backend()
    k = int(cfg.forward.k)

    def retrieve(q):
        hits = backend.bm25_search(q.question, k)
        return hits, build_context([], hits, None, int(cfg.forward.max_context_tokens), backend=backend)

    _run(cfg, retrieve, limit)


def run_fusion(cfg, limit=None) -> None:
    from biorag.forward.backend import get_backend
    from biorag.forward.expansion import build_context, rrf_fuse

    backend = get_backend()
    k = int(cfg.forward.k)
    rrf_k = int(cfg.forward.get("rrf_k", 60))

    def retrieve(q):
        lists = [backend.bm25_search(q.question, 2 * k), backend.dense_search(q.question, 2 * k)]
        source = {}
        for lst in lists:
            for h in lst:
                source.setdefault(h.doc_id, h.source)
        hits = [type(h)(h.doc_id, h.score, source[h.doc_id]) for h in rrf_fuse(lists, rrf_k)[:k]]
        return hits, build_context([], hits, None, int(cfg.forward.max_context_tokens), backend=backend)

    _run(cfg, retrieve, limit)
