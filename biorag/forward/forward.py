"""Forward path entry point (contract C8).

    run(query, qid, kg, cfg) -> ForwardResult

question -> linked concepts -> ranked 2-hop KG paths -> expansion strategy -> k hits + context.
The KG is read only through KGStore methods (neighbors, docs_for, to_networkx, name).
"""
from __future__ import annotations

from biorag.common import cost
from biorag.common.schema import ForwardResult
from biorag.forward import linker as linker_mod
from biorag.forward.expansion import expand
from biorag.forward.graph_retrieval import get_paths


def run(query: str, qid: str, kg, cfg) -> ForwardResult:
    fwd = cfg.forward
    with cost.timer(qid, "forward"):
        entities = linker_mod.get_linker(cfg).link(query)
        concepts = list(dict.fromkeys(e.concept_id for e in entities))
        paths = get_paths(kg, concepts, hops=2, layers=list(fwd.layers), max_paths=int(fwd.max_paths),
                          evidence_first=fwd.get("evidence_first", "promoted"))
        # No concepts or no paths -> expand() falls back to dense_search on the raw query.
        hits, context = expand(query, paths, fwd.strategy, int(fwd.k), kg=kg, cfg=cfg,
                               concepts=concepts, qid=qid)
    return ForwardResult(entities=entities, paths=paths, hits=hits, context=context)
