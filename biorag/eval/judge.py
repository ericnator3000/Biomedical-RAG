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
    from biorag.common.llm import complete, model_for  # imported lazily so this module loads without it

    prompt = PROMPT.format(question=question.question, answer=question.answer,
                           aliases="; ".join(question.aliases) or "none", candidate=answer)
    reply = complete(prompt, role="judge", model=model_for("judge", cfg), json=True)  # honours $BIORAG_LLM_MODEL
    verdict = json.loads(reply)
    return isinstance(verdict, dict) and verdict.get("correct") in (1, "1", True)
