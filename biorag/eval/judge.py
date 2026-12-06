"""LLM judge behind the answer_acc metric. Owned by Person 4."""
from __future__ import annotations

import json

from biorag.common.schema import Question

PROMPT = """You are grading an answer to a biomedical question against a reference answer.

Question: {question}
Reference answer: {answer}
Also accepted: {aliases}
Candidate answer: {candidate}

Reply 1 if the candidate commits to the reference answer or an accepted alias as its answer, even if it \
adds detail or words it differently. Reply 0 if it names something else, hedges between several options, \
or does not answer.
Return JSON: {{"correct": 0 or 1}}"""


def is_correct(question: Question, answer: str, cfg) -> bool:
    from biorag.common.llm import complete  # Person 5's module; imported lazily so this one loads without it

    prompt = PROMPT.format(question=question.question, answer=question.answer,
                           aliases="; ".join(question.aliases) or "none", candidate=answer)
    reply = complete(prompt, role="judge", model=cfg.llm.judge_model, json=True)
    return json.loads(reply)["correct"] == 1
