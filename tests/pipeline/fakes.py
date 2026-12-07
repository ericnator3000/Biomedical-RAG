"""Spec-shaped stand-ins for modules other people own, used by Person 5's pipeline tests.

They are installed per test (conftest.py), so when the real modules land these tests
keep testing the harness in isolation. Delete a fake only if its test moves to real code.
"""
from __future__ import annotations

import types
from collections import defaultdict
from dataclasses import replace

from biorag.common import cost, llm
from biorag.common.schema import (CacheDecision, Doc, ForwardResult, Hit, IngestReport, LinkedEntity,
                                  Path, Question, Triple, article_id)

NAMES = {
    "UMLS:C0025598": "metformin",
    "UMLS:C0011860": "type 2 diabetes",
    "UMLS:C0001128": "lactic acidosis",
    "UMLS:C0065374": "lisinopril",
    "UMLS:C0011881": "diabetic nephropathy",
    "UMLS:C0020740": "ibuprofen",
    "UMLS:C0022660": "acute kidney injury",
}
ID = {v: k for k, v in NAMES.items()}

# Facts the fake extractors can read out of text (both names present -> triple).
FACTS = [
    ("metformin", "indication", "type 2 diabetes"),
    ("metformin", "side_effect", "lactic acidosis"),
    ("lisinopril", "indication", "diabetic nephropathy"),
    ("ibuprofen", "side_effect", "acute kidney injury"),
]

SEED = [Triple(ID["metformin"], "indication", ID["type 2 diabetes"], [], 1.0, "trusted", "primekg")]

DOCS = {
    "PMID:1": Doc("PMID:1", "Metformin", "Metformin is first-line therapy for type 2 diabetes.", 2020),
    "PMID:2": Doc("PMID:2", "Lactic acidosis", "Metformin can cause lactic acidosis in renal impairment.", 2019),
    "PMC1#p0": Doc("PMC1#p0", "Review", "Metformin-associated lactic acidosis is rare.", 2021),
    "PMID:3": Doc("PMID:3", "ACE inhibitors", "Lisinopril slows diabetic nephropathy.", 2018),
    "PMID:4": Doc("PMID:4", "NSAIDs", "Ibuprofen raises the risk of acute kidney injury.", 2017),
}

QUESTIONS = [
    Question("q0003", "Which kidney disease of diabetes does lisinopril treat?", "diabetic nephropathy",
             [], ["PMID:3"], [], "t1", 2),
    Question("q0001", "What drug treats type 2 diabetes?", "metformin", ["glucophage"], ["PMID:1"],
             [], "t1", 0),
    Question("q0002", "Which serious side effect does metformin cause?", "lactic acidosis", [],
             ["PMID:2", "PMC1"], [], "t1", 1),
]


def names_in(text: str) -> list[str]:
    t = text.lower()
    return [n for n in NAMES.values() if n in t]


def facts_in(text: str) -> list[tuple[str, str, str]]:
    found = set(names_in(text))
    return [f for f in FACTS if f[0] in found and f[2] in found]


class FakeKG:
    def __init__(self, triples=(), threshold=2):
        self.triples: dict = {}
        self.threshold = threshold
        self.saved_to = None
        for t in triples:
            self.triples[t.key] = replace(t, doc_ids=list(t.doc_ids))

    @classmethod
    def load(cls, path):
        kg = cls(SEED)
        kg.loaded_from = str(path)
        return kg

    def save(self, path):
        self.saved_to = str(path)

    def add(self, t):
        cur = self.triples.get(t.key)
        if cur is None:
            self.triples[t.key] = replace(t, doc_ids=list(t.doc_ids))
            return "added"
        cur.doc_ids = list(dict.fromkeys(cur.doc_ids + t.doc_ids))
        if cur.layer == "learned" and len({article_id(d) for d in cur.doc_ids}) >= self.threshold:
            cur.layer = "trusted"
            return "promoted"
        return "corroborated"

    def has_edge(self, head, relation, tail, layers):
        t = self.triples.get((head, relation, tail))
        return t if t is not None and t.layer in layers else None

    def neighbors(self, concept_ids, hops, layers):
        return [Path([t]) for t in self.triples.values()
                if t.layer in layers and (t.head in concept_ids or t.tail in concept_ids)]

    def docs_for(self, t):
        return list(self.triples[t.key].doc_ids) if t.key in self.triples else []

    def to_networkx(self, layers):
        raise NotImplementedError

    def size(self):
        n = defaultdict(int)
        for t in self.triples.values():
            n[t.layer] += 1
        return {"trusted": n["trusted"], "learned": n["learned"]}

    def name(self, concept_id):
        return NAMES.get(concept_id, concept_id)


# --------------------------------------------------------------------------- module fakes


def forward_run(query, qid, kg, cfg):
    with cost.timer(qid, "forward"):
        ents = [LinkedEntity(n, query.lower().find(n), query.lower().find(n) + len(n), ID[n], 1.0)
                for n in names_in(query)]
        cids = [e.concept_id for e in ents]
        paths = kg.neighbors(cids, 2, list(cfg.forward.layers))
        scored = sorted(DOCS, key=lambda d: (-len(set(names_in(DOCS[d].text)) & set(names_in(query))), d))
        hits = [Hit(d, float(len(DOCS) - i), "dense") for i, d in enumerate(scored[: cfg.forward.k])]
        facts = [f"{kg.name(p.triples[0].head)} {p.triples[0].relation} {kg.name(p.triples[0].tail)}"
                 for p in paths]
        context = "\n".join(facts + [DOCS[h.doc_id].text for h in hits])
    return ForwardResult(ents, paths, hits, context)


def coverage(kg, concept_ids):
    missing = [c for c in concept_ids if not kg.neighbors([c], 1, ["trusted", "learned"])]
    return CacheDecision(hit=not missing, missing=missing)


def _extract(doc, qid):
    llm.complete(doc.text, role="extract", qid=qid, json=True)
    return [Triple(ID[h], r, ID[t], [doc.doc_id], 0.6, "learned", "llm", "v1", qid)
            for h, r, t in facts_in(doc.text)]


def ingest(docs, qid, kg, cfg):
    rep = IngestReport(0, 0, 0)
    for d in docs:
        for t in _extract(d, qid):
            res = kg.add(t)
            setattr(rep, {"added": "added", "corroborated": "corroborated", "promoted": "promoted"}[res],
                    getattr(rep, res) + 1)
    return rep


def populate_random(kg, n_docs, seed, qid):
    docs = sorted(DOCS.values(), key=lambda d: d.doc_id)[:n_docs]
    return ingest(docs, qid, kg, None)


def extract_claims(text, qid):
    llm.complete(text, role="extract", qid=qid, json=True)
    return [Triple(ID[h], r, ID[t], [], 0.5, "learned", "llm", "v1", qid) for h, r, t in facts_in(text)]


def mock_llm(prompt, role, json):
    """Answers name the facts in the prompt's evidence; the judge says supported iff the
    claim's two entity names both occur in one passage line."""
    if role == "answer":
        q = prompt.rsplit("Question:", 1)[-1]
        ev = prompt.split("Question:")[0]
        facts = facts_in(ev) or facts_in(q)
        return "; ".join(f"{h} {r.replace('_', ' ')} {t}" for h, r, t in facts) or "unknown"
    if role == "judge":
        claim = prompt.split("Claim:", 1)[1].split("\n", 1)[0]
        names = names_in(claim)
        passages = prompt.split("Passages:", 1)[1].split("Claim:", 1)[0].splitlines()
        ok = len(names) >= 2 and any(all(n in p.lower() for n in names) for p in passages)
        return '{"supported": %s}' % ("true" if ok else "false")
    return "{}" if json else "ok"


def install(monkeypatch, sys_modules, evaluate=None, forward=True):
    """Swap the fakes in for the real/stub modules (forward=False keeps the real forward path)."""
    import biorag.data.corpus as corpus
    import biorag.eval.benchmark as benchmark
    import biorag.eval.metrics as metrics
    import biorag.kg.cache as cache
    import biorag.kg.extractor as extractor
    import biorag.kg.reverse as reverse
    import biorag.kg.store as store

    if forward:
        fwd = types.ModuleType("biorag.forward.forward")
        fwd.run = forward_run
        monkeypatch.setitem(sys_modules, "biorag.forward.forward", fwd)
    monkeypatch.setattr(store, "KGStore", FakeKG)
    monkeypatch.setattr(cache, "coverage", coverage)
    monkeypatch.setattr(reverse, "ingest", ingest)
    monkeypatch.setattr(reverse, "populate_random", populate_random)
    monkeypatch.setattr(extractor, "extract_claims", extract_claims)
    monkeypatch.setattr(corpus, "get", DOCS.get)
    monkeypatch.setattr(benchmark, "load_benchmark", lambda *a, **k: list(QUESTIONS))
    monkeypatch.setattr(metrics, "evaluate", evaluate or (lambda exp_id: {"n": exp_id}))
    llm.set_mock(mock_llm)
