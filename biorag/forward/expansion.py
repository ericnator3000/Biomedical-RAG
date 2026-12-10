"""Query expansion strategies (cfg.forward.strategy) and LLM context assembly.

    naive  : append every one-hop triple as text to the query, then BM25.
    append : append 1- and 2-hop concept names and relations (capped), then dense search.
    rrf    : one dense search per top path, fused with Reciprocal Rank Fusion.
    ppr    : personalised PageRank over the paths' subgraph from the query concepts;
             doc score = PPR weight of its edges x cos(query, doc).

Every strategy returns exactly k hits (fewer only if the corpus is smaller): gaps are
filled from dense_search(query) so downstream code never sees a short list. Early in the
query stream seed PrimeKG edges carry no doc_ids, so ppr leans on that backfill until the
reverse path has attached documents to edges.

With forward.fuse_query (default on) the strategy's hits are fused by RRF with plain BM25 and
dense searches on the question. On bench_v2 the graph hits alone ranked fewer gold papers than
BM25 (recall@10 0.28-0.41 vs 0.48, worst once the KG had learned edges); fused, graph hits can
only add papers, not push the question's own matches out of the top k.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import networkx as nx
import numpy as np

from biorag.common.schema import Hit, Path, article_id
from biorag.forward.backend import get_backend
from biorag.forward.graph_retrieval import path_to_text, relation_text, triple_text, unique_triples

STRATEGIES = ("naive", "append", "rrf", "ppr")
_TOKENS_PER_WORD = 1.3


def _fill(hits: list[Hit], query: str, k: int, backend) -> list[Hit]:
    """Dedupe by doc_id (first wins), then backfill from dense_search(query) up to k."""
    seen, out = set(), []
    for h in hits:
        if h.doc_id not in seen:
            seen.add(h.doc_id)
            out.append(h)
    if len(out) < k:
        for h in backend.dense_search(query, k + len(out)):
            if h.doc_id not in seen:
                seen.add(h.doc_id)
                out.append(Hit(h.doc_id, float(h.score), "dense"))
                if len(out) >= k:
                    break
    return out[:k]


# --------------------------------------------------------------------------- strategies


def _naive(query, paths, k, kg, cfg, concepts, backend):
    one_hop = [p for p in paths if len(p.triples) == 1]
    facts = [triple_text(t, kg) for t in unique_triples(one_hop)]
    text = query if not facts else query + " " + " ".join(facts)
    return backend.bm25_search(text, k)


def expansion_terms(query: str, paths: Sequence[Path], kg, max_terms: int) -> list[str]:
    """Concept names and relations along the ranked paths, not already in the query."""
    q = query.lower()
    seen, terms = set(), []
    for p in paths:
        for t in p.triples:
            for term in (kg.name(t.head), relation_text(t.relation), kg.name(t.tail)):
                key = term.lower()
                if key in seen or key in q:
                    continue
                seen.add(key)
                terms.append(term)
                if len(terms) >= max_terms:
                    return terms
    return terms


def _append(query, paths, k, kg, cfg, concepts, backend):
    # MedCPT's query encoder truncates at 64 tokens, so the query goes first and terms are capped.
    terms = expansion_terms(query, paths, kg, int(cfg.forward.append_max_terms))
    text = query if not terms else query + " " + " ".join(terms)
    return backend.dense_search(text, k)


def rrf_fuse(ranked_lists: Sequence[Sequence[Hit]], rrf_k: int = 60) -> list[Hit]:
    scores: dict[str, float] = defaultdict(float)
    for hits in ranked_lists:
        for rank, h in enumerate(hits, start=1):
            scores[h.doc_id] += 1.0 / (rrf_k + rank)
    return [Hit(d, s, "rrf") for d, s in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]


def _rrf(query, paths, k, kg, cfg, concepts, backend):
    top = list(paths[: int(cfg.forward.rrf_max_paths)])
    if not top:
        return []
    lists = [backend.dense_search(query + " " + path_to_text(p, kg), k) for p in top]
    return rrf_fuse(lists, int(cfg.forward.rrf_k))[:k]


def personalized_pagerank(paths: Sequence[Path], concepts: Sequence[str], alpha: float = 0.85) -> dict[str, float]:
    """PPR on the undirected multigraph made of the retrieved paths' triples (as in HippoRAG).

    Built from the paths rather than kg.to_networkx() so a query never touches the whole KG;
    paths are already capped at forward.max_paths.
    """
    g = nx.MultiGraph()
    for t in unique_triples(paths):
        g.add_edge(t.head, t.tail)
    seeds = [c for c in concepts if c in g]
    if not seeds:
        return {}
    return nx.pagerank(g, alpha=alpha, personalization={c: 1.0 for c in seeds})


def _ppr(query, paths, k, kg, cfg, concepts, backend):
    ppr = personalized_pagerank(paths, concepts, float(cfg.forward.ppr_alpha))
    if not ppr:
        return []
    weight: dict[str, float] = defaultdict(float)
    for t in unique_triples(paths):
        w = ppr.get(t.head, 0.0) + ppr.get(t.tail, 0.0)
        for d in kg.docs_for(t):
            weight[d] += w
    if not weight:
        return []
    doc_ids = list(weight)
    q = np.asarray(backend.encode_query(query), dtype=np.float32).reshape(-1)
    emb = np.asarray(backend.doc_embeddings(doc_ids), dtype=np.float32)
    denom = np.linalg.norm(emb, axis=1) * (np.linalg.norm(q) or 1.0)
    cos = np.divide(emb @ q, denom, out=np.zeros(len(doc_ids), dtype=np.float32), where=denom > 0)
    scored = sorted(((weight[d] * float(c), d) for d, c in zip(doc_ids, cos)), key=lambda x: (-x[0], x[1]))
    return [Hit(d, s, "ppr") for s, d in scored[:k] if s > 0]


_DISPATCH = {"naive": _naive, "append": _append, "rrf": _rrf, "ppr": _ppr}


def fuse_with_query(hits: Sequence[Hit], query: str, k: int, backend, rrf_k: int = 60) -> list[Hit]:
    """RRF of the strategy's hits with bm25_search and dense_search on the question (2k each).

    Each hit keeps the source of the first list it appears in (graph hits first), so hit.source
    still says where a document came from.
    """
    lists = [list(hits), backend.bm25_search(query, 2 * k), backend.dense_search(query, 2 * k)]
    source = {}
    for lst in lists:
        for h in lst:
            source.setdefault(h.doc_id, h.source)
    return [Hit(h.doc_id, h.score, source[h.doc_id]) for h in rrf_fuse(lists, rrf_k)]


# --------------------------------------------------------------------------- context


def _n_tokens(text: str) -> int:
    return int(len(text.split()) * _TOKENS_PER_WORD) + 1


def _fact_line(t, kg, mark_learned: bool) -> str:
    line = f"- {triple_text(t, kg)}"
    if mark_learned and t.layer == "learned":
        n = len({article_id(d) for d in t.doc_ids})
        line += f" (learned from {n} paper{'s' if n != 1 else ''}, unverified)"
    return line


def build_context(paths: Sequence[Path], hits: Sequence[Hit], kg, max_tokens: int, max_fact_lines: int = 30,
                  backend=None, mark_learned: bool = False) -> str:
    """KG facts first (they are short and dense), then passages in rank order, within budget.

    mark_learned (forward.mark_learned) tags facts still in the learned layer with their paper count,
    so the answer model can tell a single-paper extraction from a PrimeKG or promoted fact.
    """
    backend = backend or get_backend()
    parts, used = [], 0
    facts = [_fact_line(t, kg, mark_learned) for t in unique_triples(paths)[:max_fact_lines]]
    if facts:
        block = "Knowledge graph facts:\n" + "\n".join(facts)
        parts.append(block)
        used += _n_tokens(block)
    passages = []
    for h in hits:
        doc = backend.get_doc(h.doc_id)
        if doc is None:
            continue
        p = f"[{doc.doc_id}] {doc.title}\n{doc.text}".strip()
        cost = _n_tokens(p)
        if used + cost > max_tokens:
            room = int((max_tokens - used) / _TOKENS_PER_WORD) - 1
            if room > 20:  # a truncated passage is still useful if it keeps a few sentences
                passages.append(" ".join(p.split()[:room]) + " ...")
            break
        passages.append(p)
        used += cost
    if passages:
        parts.append("Passages:\n" + "\n\n".join(passages))
    return "\n\n".join(parts)


# --------------------------------------------------------------------------- entry


def expand(query: str, paths: Sequence[Path], strategy: str, k: int, *, kg, cfg,
           concepts: Sequence[str] = (), qid: str | None = None) -> tuple[list[Hit], str]:
    """Rank passages for the query with the given strategy and build the LLM context."""
    if strategy not in _DISPATCH:
        raise ValueError(f"unknown forward.strategy {strategy!r}; expected one of {STRATEGIES}")
    backend = get_backend()
    raw = _DISPATCH[strategy](query, list(paths), k, kg, cfg, list(concepts), backend) if paths else []
    if cfg.forward.get("fuse_query", False):
        raw = fuse_with_query(raw, query, k, backend, int(cfg.forward.get("rrf_k", 60)))
    hits = _fill(raw, query, k, backend)
    context = build_context(paths, hits, kg, int(cfg.forward.max_context_tokens),
                            int(cfg.forward.get("max_fact_lines", 30)), backend,
                            bool(cfg.forward.get("mark_learned", False)))
    return hits, context
