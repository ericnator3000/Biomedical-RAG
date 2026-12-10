from biorag.common.schema import Path, Triple
from biorag.forward.graph_retrieval import get_paths, path_to_text, rank_paths, unique_triples

T2DM, LISIN, NEPH = "UMLS:C0011860", "UMLS:C0065374", "UMLS:C0011881"


def test_get_paths_one_and_two_hop(kg):
    paths = get_paths(kg, [LISIN], hops=2, layers=["trusted", "learned"])
    lengths = {len(p.triples) for p in paths}
    assert lengths == {1, 2}
    assert all(LISIN in {p.triples[0].head, p.triples[0].tail} for p in paths)


def test_bridge_paths_rank_first(kg):
    paths = get_paths(kg, [T2DM, LISIN], hops=2, layers=["trusted", "learned"])
    first = paths[0]
    nodes = {c for t in first.triples for c in (t.head, t.tail)}
    assert {T2DM, LISIN} <= nodes  # T2DM -> nephropathy <- lisinopril


def test_layers_filter(kg):
    trusted = get_paths(kg, [LISIN], hops=2, layers=["trusted"])
    assert all(t.layer == "trusted" for p in trusted for t in p.triples)
    both = get_paths(kg, [LISIN], hops=2, layers=["trusted", "learned"])
    assert len(both) > len(trusted)


def test_hops_one(kg):
    assert all(len(p.triples) == 1 for p in get_paths(kg, [T2DM], hops=1, layers=["trusted"]))


def test_no_concepts():
    assert get_paths(None, [], hops=2) == []


def test_max_paths_prunes_hub():
    hub = "UMLS:HUB"
    triples = [Triple(hub, "associated_with", f"UMLS:N{i}", layer="learned", confidence=i / 1000) for i in range(1000)]
    triples.append(Triple(hub, "associated_with", "UMLS:Q", layer="trusted"))
    paths = [Path([t]) for t in triples] + [Path([triples[0]])]  # duplicate is dropped
    out = rank_paths(paths, [hub, "UMLS:Q"], max_paths=50)
    assert len(out) == 50
    assert out[0].triples[0].tail == "UMLS:Q"  # bridge + trusted first
    assert out[1].triples[0].confidence == 0.999  # then by confidence


def test_document_backed_paths_rank_before_undocumented():
    q = ["UMLS:A", "UMLS:B"]
    seed = Path([Triple("UMLS:A", "indication", "UMLS:B", layer="trusted", source="primekg")])
    learned = Path([Triple("UMLS:A", "drug_effect", "UMLS:B", doc_ids=["PMID:1"], confidence=0.5)])
    other = Path([Triple("UMLS:A", "drug_effect", "UMLS:C", doc_ids=["PMID:2"])])
    assert rank_paths([other, seed, learned], q, max_paths=3) == [learned, seed, other]  # bridge first


def test_text_helpers(kg):
    p = Path([Triple(T2DM, "complication", NEPH), Triple(LISIN, "indication", NEPH)])
    assert path_to_text(p, kg) == ("type 2 diabetes mellitus complication diabetic nephropathy; "
                                   "lisinopril indication diabetic nephropathy")
    assert len(unique_triples([p, p])) == 2
