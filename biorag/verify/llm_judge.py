"""LLM-judge verifier (Person 5 item 5, contract C11).

    verify(answer, hits, kg, qid, cfg=None) -> list[ClaimLabel]

For each claim from extract_claims(answer):
  graph        kg.has_edge(head, relation, tail) in either layer
  passage      otherwise, if one judge call (role="judge") says a hit supports it
  unsupported  otherwise

The judge must be a different model from the answer model (checked here). `cfg` is an
optional addition to the spec signature; without it the config set by llm.configure()
(the harness does this) decides the models.
"""
from __future__ import annotations

import json

from biorag.common import llm
from biorag.common.schema import ClaimLabel
from biorag.verify.common import ALL_LAYERS, claim_text, claims_of, doc_text, hit_docs

JUDGE_PROMPT_VERSION = "j1"

JUDGE_PROMPT = """You check whether biomedical evidence supports a claim.

Passages:
{passages}

Claim: {claim}

Does at least one passage state or directly imply the claim? Judge only from the passages,
not from your own knowledge. Reply with JSON: {{"supported": true or false, "passage": <passage number or null>}}"""


def judge_model(cfg=None) -> str:
    judge, ans = llm.model_for("judge", cfg), llm.model_for("answer", cfg)
    if judge == ans and not judge.startswith("mock"):
        raise ValueError(f"llm.judge_model must differ from llm.answer_model (both {judge!r})")
    return judge


def build_prompt(claim: str, docs) -> str:
    passages = "\n".join(f"[{i}] ({d.doc_id}) {doc_text(d)}" for i, d in enumerate(docs, 1))
    return JUDGE_PROMPT.format(passages=passages, claim=claim)


def parse_supported(text: str) -> bool:
    try:
        v = json.loads(text)
    except ValueError:
        return False
    return isinstance(v, dict) and v.get("supported") is True


def verify(answer: str, hits, kg, qid: str, cfg=None) -> list[ClaimLabel]:
    claims = claims_of(answer, qid)
    if not claims:
        return []
    model = judge_model(cfg)
    docs = None
    labels = []
    for t in claims:
        text = claim_text(t, kg)
        found = kg.has_edge(t.head, t.relation, t.tail, ALL_LAYERS)
        if found is not None:
            labels.append(ClaimLabel(text, found, "graph"))
            continue
        if docs is None:
            docs = hit_docs(hits)
        supported = bool(docs) and parse_supported(
            llm.complete(build_prompt(text, docs), role="judge", qid=qid, model=model, json=True))
        labels.append(ClaimLabel(text, t, "passage" if supported else "unsupported"))
    return labels
