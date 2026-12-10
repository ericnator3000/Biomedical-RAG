"""Answer step (Person 5 item 2): answer(query, context, qid, cfg) -> str via complete(role="answer")."""
from __future__ import annotations

from biorag.common import llm

ANSWER_PROMPT_VERSION = "a2"

_WITH_CONTEXT = """You are a biomedical expert answering a question from the evidence below.

Evidence (knowledge-graph facts and passages):
{context}

Question: {query}

Start with the answer itself (a few words naming the drug, disease, gene or other entity).
Then write one or two sentences stating the facts that connect the question to the answer,
naming each entity explicitly.

The evidence is incomplete and much of it may be irrelevant. In the knowledge-graph facts,
"indication" means the drug treats the disease; "contraindication" means the drug must not be
used in it, so it is never evidence that the drug treats or causes that disease. Use the
evidence only where it states what the question asks. If it does not, ignore it and give the
best answer from your own knowledge. Always name an answer that fits every part of the question.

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
