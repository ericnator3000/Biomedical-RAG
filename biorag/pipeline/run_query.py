"""Per-query pipeline (Person 5 item 3): run_query(q, kg, cfg) -> RunRecord.

Spec steps, in order:
  1. cd = coverage(kg, concept IDs linked from the question)
  2. fr = forward.run(q.question, q.qid, kg, cfg)
  3. ans = answer(q.question, fr.context, q.qid, cfg)
  4. if cfg.kg.population == "query" and not cd.hit: ingest(docs of fr.hits, q.qid, kg, cfg)
  5. labels = verify(...) per cfg.verifier
  6. RunRecord(..., kg_size=kg.size(), cost=cost.for_query(q.qid))

Steps 1 and 2 both link the question. Neither changes the KG, so coverage is computed
from fr.entities (the forward path's own link() call) to avoid running the linker twice.
Coverage is only needed, and only computed, when population == "query".

Other people's modules are looked up at call time (importlib), so tests can install
fakes in sys.modules and their real modules drop in without changes here.
"""
from __future__ import annotations

import importlib

from biorag.common import config as config_mod
from biorag.common import cost
from biorag.common.schema import Question, RunRecord
from biorag.pipeline.answer import answer


def _mod(name: str):
    return importlib.import_module(name)


def concepts_of(entities) -> list[str]:
    return list(dict.fromkeys(e.concept_id for e in entities))


def run_query(q: Question, kg, cfg, *, exp_id: str | None = None,
              config_hash: str | None = None) -> RunRecord:
    qid = q.qid
    population = cfg.kg.population

    fr = _mod("biorag.forward.forward").run(q.question, qid, kg, cfg)

    cd = None
    if population == "query":
        cd = _mod("biorag.kg.cache").coverage(kg, concepts_of(fr.entities))

    ans = answer(q.question, fr.context, qid, cfg)

    if cd is not None and not cd.hit:
        corpus = _mod("biorag.data.corpus")
        docs = [d for d in (corpus.get(h.doc_id) for h in fr.hits) if d is not None]
        _mod("biorag.kg.reverse").ingest(docs, qid, kg, cfg)

    from biorag.verify import run_verifier

    labels = run_verifier(cfg.verifier, ans, fr.hits, kg, qid, cfg)

    return RunRecord(
        qid=qid,
        stream_idx=q.stream_idx,
        exp_id=exp_id or cfg.exp_id,
        config_hash=config_hash or config_mod.config_hash(cfg),
        hits=list(fr.hits),
        answer=ans,
        claim_labels=labels,
        kg_size=dict(kg.size()),
        cost=cost.for_query(qid),
    )
