"""Benchmark v2: findable, fact-checked questions with shared facts -> bench_v2/.

    python -m biorag.eval.build_benchmark_v2 [--topics 60] [--per-topic 10] [--out bench_v2]

Same 2-hop chains and files as build_benchmark, but a question is kept only if
  1. its two named concepts differ and do not give the answer away (no shared words),
  2. for each hop, a document naming both concepts is in the top --depth BM25 or dense hits for the question,
  3. the judge model confirms that those documents state both facts, and that the answer is medically
     correct and not one of several equally good ones.
Gold documents are the ones the judge picked. Questions about the same drug and topic sit next to each other in
the clustered stream and share their first fact, so a fact learned on one question can help the next.

Bias to report: (2) raises absolute recall for every system, since questions were chosen with the same
retrievers; (3) favours facts that LLMs know, so always report baseline_none next to the other runs.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pandas as pd

from biorag.common.paths import data_dir
from biorag.common.schema import Question
from biorag.eval.build_benchmark import TEMPLATES, KGIndex, Support, _fact, draft, pick_topics, splits

DOCS_PER_HOP = 2
MAX_T4 = 2  # per topic: t4 answers are always the topic itself
_GENERIC = {"disease", "disorder", "syndrome", "acute", "chronic", "severe", "type", "with", "early", "onset"}

CHECK_PROMPT = """You review a candidate question for a biomedical question-answering benchmark.

Question: {question}
Proposed answer: {answer}
Fact 1: {f1}
Fact 2: {f2}

Passages:
{passages}

Judge strictly:
- fact1_passage / fact2_passage: the number of a passage that states or directly implies that fact about
  humans, or null if none does. Merely mentioning both terms is not enough.
- correct: the proposed answer is medically correct for the question.
- best: no other answer is equally good or better known for this question.
- clear: the question is specific and sensible, and does not give its answer away.

Return JSON: {{"fact1_passage": number or null, "fact2_passage": number or null, "correct": true or false, \
"best": true or false, "clear": true or false}}"""


def words(name: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{4,}", name.lower())} - _GENERIC


def gives_away(a: str, answer: str, c: str) -> bool:
    return bool(words(a) & words(c) or words(answer) & (words(a) | words(c)))


def parse_check(text: str, n: int) -> tuple[int, int] | None:
    """0-based passage indexes for the two facts if the question passes every check, else None."""
    v = json.loads(text)
    if not isinstance(v, dict) or not all(v.get(k) is True for k in ("correct", "best", "clear")):
        return None
    p = (v.get("fact1_passage"), v.get("fact2_passage"))
    if not all(type(x) is int and 1 <= x <= n for x in p):
        return None
    return p[0] - 1, p[1] - 1


def pool(question: str, depth: int) -> list[str]:
    """Top BM25 and dense doc IDs, interleaved."""
    from biorag.data import retrieval

    b, d = retrieval.bm25_search(question, depth), retrieval.dense_search(question, depth)
    return list(dict.fromkeys(h.doc_id for pair in zip(b, d) for h in pair))


def find_docs(support: Support, ids: list[str], chain) -> list[list[str]] | None:
    """Up to DOCS_PER_HOP pool documents per hop that name both of its concepts; None if a hop has none."""
    hops: list[list[str]] = [[], []]
    for i in ids:
        d = support.corpus.get(i)
        text = f"{d.title} {d.text}".lower()
        if not support._mentions(text, chain[2]):
            continue
        for docs, end in zip(hops, (chain[0], chain[4])):
            if len(docs) < DOCS_PER_HOP and support._mentions(text, end):
                docs.append(i)
        if all(len(h) == DOCS_PER_HOP for h in hops):
            break
    return hops if all(hops) else None


def limit_answers(questions: list[Question], per_topic: int = 3, total: int = 6) -> list[Question]:
    """Cap how often one answer is used with the same first concept and overall, then renumber."""
    by_topic, overall, out = Counter(), Counter(), []
    for q in questions:
        key = (q.hop_chain[0], q.answer)
        if by_topic[key] < per_topic and overall[q.answer] < total:
            by_topic[key] += 1
            overall[q.answer] += 1
            out.append(replace(q, qid=f"q{len(out) + 1:04d}", stream_idx=len(out)))
    return out


def check(kg: KGIndex, support: Support, cand):
    from biorag.common.llm import LLMError, complete

    topic, template, chain, answer, question, hops = cand
    ids = list(dict.fromkeys(hops[0] + hops[1]))
    docs = [support.corpus.get(i) for i in ids]
    passages = "\n\n".join(f"[{n}] {d.title}\n{' '.join(d.text.split()[:350])}" for n, d in enumerate(docs, 1))
    prompt = CHECK_PROMPT.format(question=question, answer=kg.name[answer], f1=_fact(kg, *chain[0:3]),
                                 f2=_fact(kg, *chain[2:5]), passages=passages)
    try:
        picked = parse_check(complete(prompt, role="judge", qid="bench_v2", json=True), len(ids))
    except LLMError as e:
        if "cap reached" in str(e):
            raise
        return None
    return picked and list(dict.fromkeys(ids[p] for p in picked))


def build(a, log=print) -> list[Question]:
    data = Path(data_dir())
    kg = KGIndex(pd.read_parquet(data / "seed_kg.parquet", columns=["head", "relation", "tail"]),
                 pd.read_parquet(data / "concepts.parquet"))
    support = Support(kg)
    rng = random.Random(a.seed)
    cands, tried = [], 0
    for topic in pick_topics(kg, support, a.topics):
        for template in TEMPLATES:
            pool_c = sorted(kg.candidates(topic, template))
            rng.shuffle(pool_c)
            found = 0
            for chain, answer in pool_c[: a.max_candidates]:
                names = [kg.name.get(c, c) for c in (chain[0], answer, chain[4])]
                if found >= (4 if template == "t4" else a.max_checks) or gives_away(*names):
                    continue
                tried += 1
                q = TEMPLATES[template][2].format(a=names[0], c=names[2])
                hops = find_docs(support, pool(q, a.depth), chain)
                if hops:
                    found += 1
                    cands.append((topic, template, chain, answer, q, hops))
    log(f"{tried} chains tried, {len(cands)} findable in the top {a.depth}")
    if a.dry_run:
        return []
    with ThreadPoolExecutor(a.workers) as ex:
        gold = list(ex.map(lambda c: check(kg, support, c), cands))
    kept = [(c, g) for c, g in zip(cands, gold) if g]
    log(f"{len(kept)} passed the fact check {dict(Counter(c[1] for c, _ in kept))}")

    by_topic = defaultdict(list)
    for c, g in kept:
        by_topic[c[0]].append((c, g))
    questions: list[Question] = []
    for topic, rows in by_topic.items():
        t4 = [r for r in rows if r[0][1] == "t4"][:MAX_T4]
        rows = [r for r in rows if r[0][1] != "t4"]
        n = Counter(r[0][3] for r in rows)
        rows.sort(key=lambda r: (-n[r[0][3]], r[0][3], r[0][1]))  # drugs with several questions first
        for (_, template, chain, answer, q, _), g in (rows[: a.per_topic - len(t4)] + t4):
            qid = f"q{len(questions) + 1:04d}"
            text, aliases = draft(kg, chain, answer, template, qid, True)
            if not set(g) <= set(pool(text, a.depth)):  # rewording must not lose the gold documents
                text = q
            questions.append(Question(qid, text, kg.name[answer], aliases, g, chain, template, len(questions)))
    return limit_answers(questions)


def save(qs: list[Question], out_dir: str, seed: int = 0) -> None:
    from biorag.data.build_heldout_kg import hop_pairs
    from biorag.eval.benchmark import write_questions

    out = Path(out_dir)
    write_questions(qs, out)
    order = [q.qid for q in qs]
    random.Random(seed).shuffle(order)
    (out / "streams.json").write_text(json.dumps({"shuffled": order}, indent=0), encoding="utf-8")
    (out / "splits.json").write_text(json.dumps(splits(qs), indent=0), encoding="utf-8")
    seen, shared = set(), 0
    for q in qs:
        pairs = hop_pairs([q])
        shared += bool(pairs & seen)
        seen |= pairs
    print(f"{len(qs)} questions -> {out} {dict(Counter(q.template for q in qs))}; "
          f"{shared} share a fact with an earlier question")


def main(argv=None) -> None:
    from biorag.common import config, llm
    from biorag.data import corpus
    from biorag.eval.benchmark import validate

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topics", type=int, default=60)
    ap.add_argument("--per-topic", type=int, default=10)
    ap.add_argument("--depth", type=int, default=50)
    ap.add_argument("--max-candidates", type=int, default=150, help="chains tried per topic and template")
    ap.add_argument("--max-checks", type=int, default=12, help="findable chains fact-checked per topic and template")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true", help="count findable chains, no LLM calls")
    ap.add_argument("--out", default="bench_v2")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    llm.configure(config.load())
    qs = build(a)
    if not qs:
        return
    validate(qs, corpus.ids(), json.loads((Path(data_dir()) / "relations.json").read_text(encoding="utf-8")))
    save(qs, a.out, a.seed)


if __name__ == "__main__":
    main()
