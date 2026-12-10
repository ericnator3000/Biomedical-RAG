import pytest

from biorag.common import config, cost
from biorag.common.schema import ForwardResult, Hit, Path, Triple
from biorag.forward.expansion import (STRATEGIES, build_context, expand, expansion_terms,
                                      personalized_pagerank, rrf_fuse)
from biorag.forward.forward import run

QUESTION = "Which complication of type 2 diabetes is treated by lisinopril?"
T2DM, LISIN = "UMLS:C0011860", "UMLS:C0065374"


def _cfg(strategy, k=5, fuse_query=False, **fwd):
    return config.load(overrides={"forward": {"strategy": strategy, "k": k, "fuse_query": fuse_query, **fwd}})


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_each_strategy_returns_exactly_k_unique_hits(strategy, linker, backend, kg):
    fr = run(QUESTION, "q0001", kg, _cfg(strategy))
    assert isinstance(fr, ForwardResult)
    assert len(fr.hits) == 5
    assert len({h.doc_id for h in fr.hits}) == 5
    assert all(h.doc_id in backend.docs for h in fr.hits)
    assert all(h.source in {"bm25", "dense", "kg", "rrf", "ppr"} for h in fr.hits)
    assert fr.entities and fr.paths and fr.context


@pytest.mark.parametrize("strategy,source", [("naive", "bm25"), ("append", "dense"), ("rrf", "rrf"), ("ppr", "ppr")])
def test_strategy_hit_source(strategy, source, linker, backend, kg):
    fr = run(QUESTION, "q0001", kg, _cfg(strategy))
    assert fr.hits[0].source == source


def test_ppr_ranks_gold_evidence_first(linker, backend, kg):
    fr = run(QUESTION, "q0001", kg, _cfg("ppr"))
    assert fr.hits[0].doc_id == "PMID:3"  # lisinopril + diabetic nephropathy + type 2 diabetes


def test_ppr_backfills_when_kg_edges_have_no_docs(linker, backend, kg):
    for t in kg.triples.values():
        t.doc_ids = []
    fr = run(QUESTION, "q0001", kg, _cfg("ppr"))
    assert len(fr.hits) == 5 and all(h.source == "dense" for h in fr.hits)


def test_no_entities_falls_back_to_dense(linker, backend, kg):
    fr = run("How do inhaled corticosteroids help?", "q0002", kg, _cfg("ppr"))
    assert fr.entities == [] and fr.paths == []
    assert len(fr.hits) == 5 and all(h.source == "dense" for h in fr.hits)
    assert fr.hits[0].doc_id == "PMID:18"
    assert "Knowledge graph facts" not in fr.context


def test_layers_config_is_respected(linker, backend, kg):
    fr = run(QUESTION, "q0001", kg, _cfg("ppr", layers=["trusted"]))
    assert all(t.layer == "trusted" for p in fr.paths for t in p.triples)


def test_unknown_strategy_raises(linker, backend, kg):
    with pytest.raises(ValueError):
        run(QUESTION, "q0001", kg, _cfg("bogus"))


def test_cost_timer_records_forward_time(linker, backend, kg):
    cost.reset()
    run(QUESTION, "q0042", kg, _cfg("rrf"))
    assert cost.for_query("q0042")["gpu_s"] > 0


def test_rrf_respects_max_paths(linker, backend, kg):
    backend.calls.clear()
    run(QUESTION, "q0001", kg, _cfg("rrf", rrf_max_paths=3))
    assert backend.calls["dense"] <= 3 + 1  # 3 per-path searches + at most one backfill


def test_rrf_fuse_math():
    a = [Hit("d1", 9, "dense"), Hit("d2", 8, "dense")]
    b = [Hit("d2", 5, "dense"), Hit("d3", 4, "dense")]
    fused = rrf_fuse([a, b], rrf_k=60)
    assert [h.doc_id for h in fused] == ["d2", "d1", "d3"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)


def test_personalized_pagerank_favours_seeds(kg):
    paths = [Path([Triple(T2DM, "complication", "UMLS:C0011881")]),
             Path([Triple(LISIN, "indication", "UMLS:C0011881")]),
             Path([Triple(LISIN, "indication", "UMLS:C0020538")])]
    ppr = personalized_pagerank(paths, [T2DM])
    # Mass falls off with distance from the seed: T2DM -> nephropathy -> lisinopril -> hypertension.
    assert ppr[T2DM] > ppr[LISIN] > ppr["UMLS:C0020538"]
    assert sum(ppr.values()) == pytest.approx(1.0)
    assert personalized_pagerank(paths, ["UMLS:NOT_IN_GRAPH"]) == {}


def test_expansion_terms_capped_and_exclude_query_words(kg):
    paths = kg.neighbors([LISIN], 2, ["trusted", "learned"])
    terms = expansion_terms("lisinopril", paths, kg, max_terms=4)
    assert len(terms) == 4 and "lisinopril" not in [t.lower() for t in terms]


def test_context_budget_and_order(backend, kg):
    paths = kg.neighbors([LISIN], 2, ["trusted", "learned"])
    hits = [Hit(d, 1.0, "dense") for d in backend.ids[:10]]
    ctx = build_context(paths, hits, kg, max_tokens=80, max_fact_lines=3, backend=backend)
    assert ctx.index("Knowledge graph facts") < ctx.index("Passages")
    assert ctx.count("\n- ") == 3
    assert len(ctx.split()) * 1.3 <= 80 + 10


def test_context_marks_unpromoted_learned_facts(backend, kg):
    from biorag.common.schema import Path, Triple

    learned = Triple(LISIN, "drug_effect", "UMLS:C0002994", doc_ids=["PMC1#p1", "PMC1#p2"], confidence=0.6)
    promoted = Triple(LISIN, "indication", "UMLS:C0020538", doc_ids=["PMID:1", "PMID:2"], layer="trusted")
    paths = [Path([learned]), Path([promoted])]
    plain = build_context(paths, [], kg, max_tokens=500, backend=backend)
    assert "unverified" not in plain
    marked = build_context(paths, [], kg, max_tokens=500, backend=backend, mark_learned=True)
    lines = marked.splitlines()[1:]
    assert lines[0].endswith("(learned from 1 paper, unverified)")  # two chunks of one article
    assert "unverified" not in lines[1]  # promoted facts are not tagged


def test_expand_without_paths_uses_dense(backend, kg):
    hits, ctx = expand("ibuprofen kidney", [], "rrf", 3, kg=kg, cfg=_cfg("rrf", k=3))
    assert [h.source for h in hits] == ["dense"] * 3
    assert ctx.startswith("Passages:")


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_fuse_query_keeps_k_hits_and_graph_hits(strategy, linker, backend, kg):
    plain = run(QUESTION, "q0001", kg, _cfg(strategy))
    fused = run(QUESTION, "q0001", kg, _cfg(strategy, fuse_query=True))
    assert len(fused.hits) == 5 and len({h.doc_id for h in fused.hits}) == 5
    assert plain.hits[0].doc_id in {h.doc_id for h in fused.hits}


def test_fuse_query_without_paths_mixes_bm25_and_dense(linker, backend, kg):
    fr = run("How do inhaled corticosteroids help?", "q0002", kg, _cfg("ppr", fuse_query=True))
    assert len(fr.hits) == 5 and {h.source for h in fr.hits} <= {"bm25", "dense"}
