"""Build the benchmark (spec Person 4 item 1, contract C12): bench/questions.jsonl, streams.json, splits.json.

    python -m biorag.eval.build_benchmark [--topics 15] [--per-topic 10] [--draft llm|template] [--out bench]

Every question is a 2-hop chain through the seed KG whose answer is the middle (bridge) entity,
so answering needs both hops:
    t1  D1 -indication_rev-> X -contraindication-> D2      "drug for D1 that is contraindicated in D2"
    t2  D  -indication_rev-> X -drug_effect-> E            "drug for D that can cause E"
    t3  D  -off-label use_rev-> X -indication-> D2         "drug indicated for D2, used off-label for D"
    t4  X  -indication-> D -disease_phenotype_positive-> P "disease treated by X that presents with P"
A chain is kept only if
  - its answer is unique in the seed KG (no other entity satisfies both hops), and
  - each hop has a supporting corpus document that names both of its entities.
That document per hop is the question's gold evidence.
Topics are common diseases with many indications and good corpus coverage. questions.jsonl is in the
clustered order (topic by topic); streams.json holds a seeded shuffle; splits.json a 30-question dev
split stratified by template (used to tune the linker threshold).
The question wording comes from complete(role="draft") (Sonnet), with a template fallback.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from biorag.common.paths import data_dir
from biorag.common.schema import Question

TEMPLATES = {
    "t1": ("indication_rev", "contraindication",
           "Which drug is indicated for {a} but contraindicated in patients with {c}?"),
    "t2": ("indication_rev", "drug_effect",
           "Which drug used to treat {a} is known to cause {c} as a side effect?"),
    "t3": ("off-label use_rev", "indication",
           "Which drug that is indicated for {c} is also used off-label to treat {a}?"),
    "t4": ("indication", "disease_phenotype_positive",
           "Which disease, treated with {a}, typically presents with {c}?"),
}
QUOTA = {"t1": 3, "t2": 3, "t3": 2, "t4": 2}  # per topic, scaled to --per-topic
DRAFT_PROMPT = """You write questions for a biomedical multi-hop question-answering benchmark.

Facts (from a biomedical knowledge graph):
  1. {f1}
  2. {f2}
Answer: {answer}

Write one natural, fluent question that a clinician or researcher might ask whose answer is "{answer}".
The question must need both facts, must name "{a}" and "{c}" (you may use a common synonym),
and must NOT contain the answer or any synonym of it. One sentence, at most 30 words.
Also list up to 3 common alternative names for the answer (brand names, abbreviations, synonyms).

Return JSON: {{"question": "...", "aliases": ["..."]}}"""

_SUFFIX = re.compile(r"\s*\((disease|disorder|finding)\)\s*$", re.I)


def _clean(name: str) -> str:
    return _SUFFIX.sub("", str(name)).strip()


class KGIndex:
    def __init__(self, seed: pd.DataFrame, concepts: pd.DataFrame):
        self.name = {c: _clean(n) for c, n in zip(concepts.concept_id, concepts.preferred_name)}
        self.syn = {c: [_clean(s) for s in (syns if syns is not None else [])]
                    for c, syns in zip(concepts.concept_id, concepts.synonyms)}
        self.out = defaultdict(lambda: defaultdict(set))   # relation -> head -> tails
        self.into = defaultdict(lambda: defaultdict(set))  # relation -> tail -> heads
        for h, r, t in seed[["head", "relation", "tail"]].itertuples(index=False):
            self.out[r][h].add(t)
            self.into[r][t].add(h)

    def variants(self, c: str) -> list[str]:
        names = [self.name.get(c, c)] + self.syn.get(c, [])
        return [n for n in dict.fromkeys(n.lower() for n in names) if len(n) >= 4]

    def candidates(self, topic: str, template: str):
        """(chain, answer) pairs anchored on `topic` whose answer is unique in the seed KG."""
        ind_dis, ind_drug = self.into["indication"], self.out["indication"]
        if template == "t1":
            for x in ind_dis[topic]:
                for d2 in self.out["contraindication"][x]:
                    if ind_dis[topic] & self.into["contraindication"][d2] == {x}:
                        yield [topic, "indication_rev", x, "contraindication", d2], x
        elif template == "t2":
            for x in ind_dis[topic]:
                for e in self.out["drug_effect"][x]:
                    if ind_dis[topic] & self.into["drug_effect"][e] == {x}:
                        yield [topic, "indication_rev", x, "drug_effect", e], x
        elif template == "t3":
            off = self.into["off-label use"][topic]
            for x in off:
                for d2 in ind_drug[x]:
                    if d2 != topic and off & ind_dis[d2] == {x}:
                        yield [topic, "off-label use_rev", x, "indication", d2], x
        elif template == "t4":
            pheno = self.out["disease_phenotype_positive"]
            for x in ind_dis[topic]:
                for p in pheno[topic]:
                    if {d for d in ind_drug[x] if p in pheno[d]} == {topic}:
                        yield [x, "indication", topic, "disease_phenotype_positive", p], topic


class Support:
    """Finds a corpus document that names both entities of a hop (BM25, then a name match)."""

    def __init__(self, kg: KGIndex, pool: int = 100):
        from biorag.data import corpus, retrieval

        self.kg, self.pool, self.corpus, self.retrieval = kg, pool, corpus, retrieval
        self._cache: dict = {}

    def _mentions(self, text: str, c: str) -> bool:
        return any(re.search(r"\b" + re.escape(v) + r"\b", text) for v in self.kg.variants(c))

    def doc(self, a: str, b: str, exclude=()) -> str | None:
        key = (a, b, tuple(exclude))
        if key not in self._cache:
            self._cache[key] = None
            if self.kg.variants(a) and self.kg.variants(b):
                query = f"{self.kg.name.get(a, a)} {self.kg.name.get(b, b)}"
                for h in self.retrieval.bm25_search(query, self.pool):
                    if h.doc_id in exclude:
                        continue
                    d = self.corpus.get(h.doc_id)
                    text = f"{d.title} {d.text}".lower()
                    if self._mentions(text, a) and self._mentions(text, b):
                        self._cache[key] = h.doc_id
                        break
        return self._cache[key]

    def doc_count(self, c: str) -> int:
        """Rough corpus frequency of a concept (docs in a BM25 pool of 200 that name it)."""
        hits = self.retrieval.bm25_search(self.kg.name.get(c, c), 200)
        return sum(self._mentions(f"{d.title} {d.text}".lower(), c)
                   for d in (self.corpus.get(h.doc_id) for h in hits))


def pick_topics(kg: KGIndex, support: Support, n: int) -> list[str]:
    diseases = sorted(kg.into["indication"], key=lambda d: -len(kg.into["indication"][d]))[: n * 4]
    scored = [(min(len(kg.into["indication"][d]), 40) * support.doc_count(d), d) for d in diseases]
    return [d for s, d in sorted(scored, reverse=True)[:n] if s > 0]


def _fact(kg, h, rel, t) -> str:
    if rel.endswith("_rev"):
        h, t, rel = t, h, rel[:-4]
    return f"{kg.name.get(h, h)} --{rel}--> {kg.name.get(t, t)}"


def draft(kg: KGIndex, chain, answer, template, qid, use_llm: bool) -> tuple[str, list[str]]:
    a, c = kg.name.get(chain[0], chain[0]), kg.name.get(chain[4], chain[4])
    ans = kg.name.get(answer, answer)
    aliases = [s for s in kg.syn.get(answer, []) if s.lower() != ans.lower()][:5]
    fallback = TEMPLATES[template][2].format(a=a, c=c)
    if not use_llm:
        return fallback, aliases
    from biorag.common.llm import LLMError, complete

    prompt = DRAFT_PROMPT.format(f1=_fact(kg, *chain[0:3]), f2=_fact(kg, *chain[2:5]), answer=ans, a=a, c=c)
    try:
        out = json.loads(complete(prompt, role="draft", qid=f"bench_{qid}", json=True))
        q = str(out.get("question", "")).strip()
        extra = [str(x).strip() for x in out.get("aliases", []) if str(x).strip()]
    except (LLMError, ValueError, AttributeError):
        return fallback, aliases
    banned = [ans.lower()] + [x.lower() for x in aliases + extra if len(x) >= 4]
    if not q or any(b in q.lower() for b in banned):
        return fallback, aliases
    return q, list(dict.fromkeys(aliases + extra))[:8]


def build(n_topics: int, per_topic: int, use_llm: bool, seed: int = 0, log=print) -> list[Question]:
    data = Path(data_dir())
    kg = KGIndex(pd.read_parquet(data / "seed_kg.parquet", columns=["head", "relation", "tail"]),
                 pd.read_parquet(data / "concepts.parquet"))
    support = Support(kg)
    topics = pick_topics(kg, support, n_topics)
    log(f"topics: {[kg.name[t] for t in topics]}")
    rng = random.Random(seed)
    scale = per_topic / sum(QUOTA.values())
    questions: list[Question] = []
    used_answers: set[tuple[str, str]] = set()
    def supported(template, cands, want):
        out = []
        for chain, answer in cands:
            if len(out) >= want:
                break
            if (answer, template) in used_answers:
                continue
            d1 = support.doc(chain[0], chain[2])
            d2 = d1 and support.doc(chain[2], chain[4], exclude=(d1,))
            if d1 and d2:
                out.append((template, chain, answer, [d1, d2]))
                used_answers.add((answer, template))
        return out

    for topic in topics:
        pools = {}
        for template in QUOTA:
            cands = list(kg.candidates(topic, template))
            rng.shuffle(cands)
            pools[template] = cands[:1500]
        got: list[tuple] = []
        for template, quota in QUOTA.items():  # quotas first, then fill the shortfall from any template
            got += supported(template, pools[template], max(1, round(quota * scale)))
        for template in QUOTA:
            if len(got) >= per_topic:
                break
            got += supported(template, pools[template], per_topic - len(got))
        for template, chain, answer, gold in got[:per_topic]:
            qid = f"q{len(questions) + 1:04d}"
            text, aliases = draft(kg, chain, answer, template, qid, use_llm)
            questions.append(Question(qid, text, kg.name.get(answer, answer), aliases, gold, chain,
                                      template, len(questions)))
        log(f"  {kg.name[topic]}: {len(got[:per_topic])} questions")
    return questions


def splits(questions: list[Question], n_dev: int = 30, seed: int = 0) -> dict:
    rng = random.Random(seed)
    by_t = defaultdict(list)
    for q in questions:
        by_t[q.template].append(q.qid)
    dev: list[str] = []
    for t, qids in sorted(by_t.items()):
        rng.shuffle(qids)
        dev += qids[: max(1, round(n_dev * len(qids) / len(questions)))]
    dev = sorted(dev)[:n_dev]
    return {"dev": dev, "test": [q.qid for q in questions if q.qid not in set(dev)]}


def main(argv=None) -> None:
    from biorag.common import config, llm
    from biorag.data import corpus
    from biorag.eval.benchmark import validate, write_questions

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topics", type=int, default=25)
    ap.add_argument("--per-topic", type=int, default=10)
    ap.add_argument("--draft", choices=["llm", "template"], default="llm")
    ap.add_argument("--out", default="bench")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    llm.configure(config.load())
    qs = build(a.topics, a.per_topic, a.draft == "llm", a.seed)
    relations = json.loads((Path(data_dir()) / "relations.json").read_text(encoding="utf-8"))
    validate(qs, corpus.ids(), relations)
    out = Path(a.out)
    write_questions(qs, out)
    order = [q.qid for q in qs]
    random.Random(a.seed).shuffle(order)
    (out / "streams.json").write_text(json.dumps({"shuffled": order}, indent=0), encoding="utf-8")
    (out / "splits.json").write_text(json.dumps(splits(qs), indent=0), encoding="utf-8")
    counts = pd.Series([q.template for q in qs]).value_counts().to_dict()
    print(f"{len(qs)} questions -> {out} {counts}")


if __name__ == "__main__":
    main()
