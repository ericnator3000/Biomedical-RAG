"""Benchmark files and checks (contract C12). Owned by Person 4.

    <bench_dir>/questions.jsonl   one Question per line; stream_idx is the clustered order (frozen at M1)
    <bench_dir>/streams.json      {stream name: [qid, ...]} for every other order, e.g. "shuffled"

The default bench_dir is bench/; the PubMedQA anchor set lives in its own directory with the same layout.
Qrels (ranx format) are derived from gold_doc_ids by build_qrels, so there is no second copy to go stale.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from typing import Iterable

from biorag.common.schema import Question, article_id

BENCH_DIR = Path("bench")
DEFAULT_STREAM = "clustered"
_CONCEPT_PREFIXES = ("UMLS:", "PKG:")


def read_questions(bench_dir: str | Path = BENCH_DIR) -> list[Question]:
    with open(Path(bench_dir) / "questions.jsonl", encoding="utf-8") as f:
        return [Question(**json.loads(line)) for line in f if line.strip()]


def write_questions(questions: Iterable[Question], bench_dir: str | Path = BENCH_DIR) -> None:
    path = Path(bench_dir) / "questions.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(asdict(q)) + "\n")


def load_benchmark(stream: str = DEFAULT_STREAM, bench_dir: str | Path = BENCH_DIR) -> list[Question]:
    """Questions in the order of `stream`, with stream_idx renumbered 0..N-1 for that order."""
    questions = sorted(read_questions(bench_dir), key=lambda q: q.stream_idx)
    if stream == DEFAULT_STREAM:
        return questions
    order = json.loads((Path(bench_dir) / "streams.json").read_text(encoding="utf-8"))[stream]
    by_qid = {q.qid: q for q in questions}
    if sorted(order) != sorted(by_qid):
        raise ValueError(f"stream {stream!r} must list every qid exactly once")
    return [replace(by_qid[qid], stream_idx=i) for i, qid in enumerate(order)]


def build_qrels(questions: Iterable[Question]) -> dict[str, dict[str, int]]:
    """{qid: {article_id: 1}}. Hits are scored at article level, so gold is collapsed the same way."""
    return {q.qid: {article_id(d): 1 for d in q.gold_doc_ids} for q in questions}


def validate(questions: list[Question], corpus_ids: Iterable[str], relations: Iterable[str]) -> None:
    """Raise ValueError listing every problem. Run before freezing questions.jsonl."""
    articles = {article_id(i) for i in corpus_ids}
    allowed = set(relations)
    problems = [f"{qid}: duplicate qid" for qid, n in Counter(q.qid for q in questions).items() if n > 1]
    for q in questions:
        missing = [d for d in q.gold_doc_ids if article_id(d) not in articles]
        if not q.gold_doc_ids or missing:
            problems.append(f"{q.qid}: gold articles missing from corpus: {missing or 'none given'}")
        chain = q.hop_chain
        if chain and (len(chain) % 2 == 0
                      or not all(c.startswith(_CONCEPT_PREFIXES) for c in chain[::2])
                      or any(r.removesuffix("_rev") not in allowed for r in chain[1::2])):
            problems.append(f"{q.qid}: malformed hop_chain {chain}")
    if problems:
        raise ValueError("\n".join(problems))
