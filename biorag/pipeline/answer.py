"""Answer step (Person 5 item 2): answer(query, context, qid, cfg) -> str via complete(role="answer")."""
from __future__ import annotations

from biorag.common import llm

ANSWER_PROMPT_VERSION = "a1"

_WITH_CONTEXT = """You are a biomedical expert answering a question from the evidence below.

Evidence (knowledge-graph facts and passages):
{context}

Question: {query}

Start with the answer itself (a few words naming the drug, disease, gene or other entity).
Then write one or two sentences stating the facts that connect the question to the answer,
naming each entity explicitly. Use the evidence when it is relevant; if it is not, answer
from your own knowledge.

Answer:"""

_NO_CONTEXT = """You are a biomedical expert.

Question: {query}

Start with the answer itself (a few words naming the drug, disease, gene or other entity).
Then write one or two sentences stating the facts that connect the question to the answer,
naming each entity explicitly.

Answer:"""


def build_prompt(query: str, context: str) -> str:
    if context and context.strip():
        return _WITH_CONTEXT.format(context=context.strip(), query=query.strip())
    return _NO_CONTEXT.format(query=query.strip())


def answer(query: str, context: str, qid: str, cfg) -> str:
    return llm.complete(build_prompt(query, context), role="answer", qid=qid,
                        model=llm.model_for("answer", cfg)).strip()
