"""Claim verifiers (Person 5).

    run_verifier(name, answer, hits, kg, qid, cfg) -> list[ClaimLabel]

name is cfg.verifier: "none" | "llm" | "flag_all" | "cooccur".
"""
from __future__ import annotations

from biorag.common.schema import ClaimLabel


def run_verifier(name: str, answer: str, hits, kg, qid: str, cfg=None) -> list[ClaimLabel]:
    if name == "none":
        return []
    if name == "llm":
        from biorag.verify.llm_judge import verify

        return verify(answer, hits, kg, qid, cfg=cfg)
    if name == "flag_all":
        from biorag.verify.naive import verify_flag_all

        return verify_flag_all(answer, hits, kg, qid)
    if name == "cooccur":
        from biorag.verify.naive import verify_cooccur

        return verify_cooccur(answer, hits, kg, qid)
    raise ValueError(f"unknown verifier {name!r}; expected none | llm | flag_all | cooccur")
