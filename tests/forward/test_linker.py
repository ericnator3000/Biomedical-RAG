import pandas as pd
import pytest

from biorag.forward import linker as linker_mod
from tests.fakes import CONCEPTS, TrigramEncoder

QUESTION = "Which complication of type 2 diabetes is treated by lisinopril?"
CONCEPT_IDS = {c[0] for c in CONCEPTS}


def test_link_returns_namespaced_ids_in_vocabulary(linker):
    ents = linker.link(QUESTION)
    ids = [e.concept_id for e in ents]
    assert ids == ["UMLS:C0011860", "UMLS:C0065374"]
    assert all(i.startswith("UMLS:") and i in CONCEPT_IDS for i in ids)


def test_link_offsets_match_text(linker):
    for e in linker.link(QUESTION):
        assert QUESTION[e.start:e.end] == e.span


def test_longest_match_wins_over_nested_name(linker):
    # "type 2 diabetes" must not also produce "diabetes" (C0011849) from the same span.
    ids = [e.concept_id for e in linker.link("Is type 2 diabetes common?")]
    assert ids == ["UMLS:C0011860"]


def test_link_dedupes_by_concept(linker):
    ents = linker.link("Metformin, also called glucophage: does metformin cause lactic acidosis?")
    ids = [e.concept_id for e in ents]
    assert ids.count("UMLS:C0025598") == 1 and "UMLS:C0001128" in ids


def test_link_synonym_and_abbreviation_entries(linker):
    ids = {e.concept_id for e in linker.link("Do NSAIDs cause AKI?")}
    assert ids == {"UMLS:C0003211", "UMLS:C0022660"}


def test_link_empty_and_no_entities(linker):
    assert linker.link("") == []
    assert linker.link("What is the weather like today?") == []


def test_normalize(linker):
    assert linker.normalize("Metformin") == "UMLS:C0025598"
    assert linker.normalize("  metformin hydrochloride. ") == "UMLS:C0025598"
    assert linker.normalize("metformins") == "UMLS:C0025598"  # fuzzy, above threshold
    assert linker.normalize("xyzzy") is None
    assert linker.normalize("") is None


def test_normalize_many_matches_normalize_and_batches(linker):
    names = ["ibuprofen", "high blood pressure", "qwertyuiop", "lisinoprill", ""]
    linker.encoder.calls = 0
    out = linker.normalize_many(names)
    assert out == [linker.normalize(n) for n in names]
    assert out[:2] == ["UMLS:C0020740", "UMLS:C0020538"] and out[2] is None and out[4] is None
    assert linker.encoder.calls == 1  # one batched encode; later normalize() calls hit the cache


def test_threshold_is_respected(linker):
    linker.threshold = 0.99
    assert linker.normalize("metformins") is None
    assert linker.normalize("metformin") == "UMLS:C0025598"  # exact match scores 1.0


def test_module_level_api_uses_installed_linker(linker):
    assert linker_mod.normalize("insulin") == "UMLS:C0021641"
    assert [e.concept_id for e in linker_mod.link("insulin")] == ["UMLS:C0021641"]


def test_index_cache_roundtrip(concepts_path, tmp_path):
    enc = TrigramEncoder()
    out = tmp_path / "idx"
    built = linker_mod.build_index(concepts_path, enc, out)
    loaded = linker_mod.load_index(concepts_path, out)
    assert loaded is not None and loaded.names == built.names
    assert list(loaded.concept_ids) == list(built.concept_ids)
    assert loaded.preferred["UMLS:C0025598"] == "metformin"
    # A different synonym cap means a different index: the cache must not be reused.
    assert linker_mod.load_index(concepts_path, out, max_synonyms=3) is None


def test_shared_name_prefers_preferred_name_owner(tmp_path):
    p = tmp_path / "c.parquet"
    pd.DataFrame([("UMLS:A", "alpha", ["shared"], "x"), ("UMLS:B", "shared", [], "x")],
                 columns=["concept_id", "preferred_name", "synonyms", "semantic_type"]).to_parquet(p)
    names, _ = linker_mod.concept_names(pd.read_parquet(p))
    assert dict(zip(names["name"], names["concept_id"]))["shared"] == "UMLS:B"


@pytest.mark.models
def test_real_sapbert_and_scispacy(concepts_path):
    pytest.importorskip("transformers")
    pytest.importorskip("spacy")
    enc = linker_mod.SapBertEncoder()
    lk = linker_mod.Linker(linker_mod.build_index(concepts_path, enc), enc, linker_mod.ScispacySpans(), 0.7)
    ids = {e.concept_id for e in lk.link("Which complication of type 2 diabetes is treated by lisinopril?")}
    assert {"UMLS:C0011860", "UMLS:C0065374"} <= ids
    assert lk.normalize("renal failure, acute") == "UMLS:C0022660"
    assert lk.normalize("Glucophage XR") == "UMLS:C0025598"


def test_eval_linking_threshold_sweep(linker, tmp_path, monkeypatch):
    import json

    from biorag.forward import eval_linking

    bench = tmp_path / "bench"
    bench.mkdir()
    qs = [{"qid": f"q{i:04d}", "question": QUESTION, "stream_idx": i,
           "hop_chain": ["UMLS:C0011860", "complication", "UMLS:C0011881", "indication_rev", "UMLS:C0065374"]}
          for i in range(4)]
    (bench / "questions.jsonl").write_text("\n".join(json.dumps(q) for q in qs), encoding="utf-8")
    (bench / "splits.json").write_text(json.dumps({"dev": ["q0000", "q0002"]}), encoding="utf-8")
    monkeypatch.setattr(eval_linking, "get_linker", lambda: linker)
    rows = [(q, linker.link(q["question"])) for q in qs]
    r = eval_linking.score(rows, linker, 0.7)
    # both named endpoints (diabetes, lisinopril) link; the unnamed middle (nephropathy) does not
    assert r["recall_named"] == 1.0 and abs(r["recall_all"] - 2 / 3) < 1e-9
    eval_linking.main(["--bench", str(bench)])
