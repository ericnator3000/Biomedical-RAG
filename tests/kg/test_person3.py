
import csv
import json
import sys
from types import ModuleType

import pytest

from biorag.common import cost
from biorag.common.config import load
from biorag.common.schema import Doc, Triple

from biorag.kg import extractor, reverse
from biorag.kg.cache import coverage
from biorag.kg.store import KGStore
from biorag.kg.layer_analysis import layer_stats, write_stats


# Synthetic concept identifiers.
A, B, C = "PKG:1", "PKG:2", "PKG:3"


def test_promotion():

    kg = KGStore()

    first = Triple(
        A, "indication", B,
        ["PMC123#p1"], 0.6
    )

    assert kg.add(first) == "added"

    # Duplicate evidence must not cause promotion.
    assert kg.add(first) == "corroborated"

    # Different chunks of the same article
    # are not independent evidence.
    assert kg.add(
        Triple(
            A, "indication", B,
            ["PMC123#p2"], 0.8
        )
    ) == "corroborated"

    assert kg.size() == {
        "trusted": 0,
        "learned": 1
    }

    # Evidence from a second article causes promotion.
    assert kg.add(
        Triple(
            A, "indication", B,
            ["PMID:42"], 0.9
        )
    ) == "promoted"

    assert kg.size() == {
        "trusted": 1,
        "learned": 0
    }

    stored = kg.has_edge(
        A, "indication", B, ["trusted"]
    )

    assert stored.confidence == 0.9

    assert kg.docs_for(first) == [
        "PMC123#p1",
        "PMC123#p2",
        "PMID:42"
    ]

    # Adding a triple must not modify the original object.
    assert first.layer == "learned"


def test_paths():

    kg = KGStore()

    kg.add(
        Triple(
            A, "indication", B,
            layer="trusted",
            source="primekg"
        )
    )

    kg.add(
        Triple(C, "drug_effect", B)
    )

    paths = kg.neighbors(
        [A], 2, kg.layers
    )

    assert {
        len(p.triples) for p in paths
    } == {1, 2}

    # Exclude learned edges when reading trusted only.
    assert len(
        kg.neighbors([A], 2, ["trusted"])
    ) == 1

    # Preserve the original direction of an edge.
    assert kg.has_edge(
        B, "indication", A, kg.layers
    ) is None

    graph = kg.to_networkx(kg.layers)

    assert (
        graph[C][B]["drug_effect"]["triple"].head
        == C
    )

    assert kg.name(A) == A


def test_cache():

    kg = KGStore()

    kg.add(
        Triple(
            A, "indication", B,
            layer="trusted",
            source="primekg"
        )
    )

    # Original spec (kg.coverage: any): an existing edge provides coverage.
    kg.require_document_evidence = False
    assert coverage(kg, [A, B]).hit

    assert coverage(
        kg, [A, C]
    ).missing == [C]

    assert not coverage(kg, []).hit

    # Default (kg.coverage: docs): only document-backed edges count.
    kg.require_document_evidence = True

    assert not coverage(kg, [A]).hit

    kg.add(
        Triple(
            A, "indication", B,
            ["PMID:1"]
        )
    )

    assert coverage(kg, [A]).hit


def test_snapshot(tmp_path, monkeypatch):

    pytest.importorskip("pyarrow")

    monkeypatch.setenv(
        "BIORAG_DATA", str(tmp_path)
    )

    kg = KGStore()

    path = tmp_path / "seed_kg.parquet"

    # Test saving and loading an empty graph.
    kg.save(str(path))

    assert KGStore.load(
        str(path)
    ).size() == kg.size()

    # Test saving and loading a populated graph.
    kg.add(
        Triple(
            A, "indication", B,
            ["PMID:1"]
        )
    )

    kg.save(str(path))

    restored = KGStore.load(str(path))

    assert restored.triples == kg.triples
    assert restored.size() == kg.size()


def test_extractor(tmp_path, monkeypatch):

    monkeypatch.setenv(
        "BIORAG_DATA", str(tmp_path)
    )

    # Temporary relation vocabulary for testing.
    (tmp_path / "relations.json").write_text(
        '["indication"]'
    )

    rows = [
        {
            "head": "drug",
            "relation": "indication",
            "tail": "disease",
            "confidence": 0.8
        },
        {
            "head": "drug",
            "relation": "invalid",
            "tail": "disease",
            "confidence": 0.9
        },
        {
            "head": "unknown",
            "relation": "indication",
            "tail": "disease",
            "confidence": 0.7
        }
    ]

    calls = []

    # Mock Person 5's LLM client.
    def fake_complete(prompt, qid):

        calls.append(qid)

        return json.dumps({
            "triples": rows
        })

    monkeypatch.setattr(
        extractor,
        "_complete",
        fake_complete
    )

    # Mock Person 2's entity normalization.
    monkeypatch.setattr(
        extractor,
        "_normalize",
        lambda names: [
            {"drug": A, "disease": B}.get(n)
            for n in names
        ]
    )

    # Check extraction on five synthetic documents.
    for i in range(5):

        doc = Doc(
            f"PMID:{i + 1}",
            "Study",
            "Drug treats disease"
        )

        result = extractor.extract(
            doc, "q0001"
        )

        assert len(result) == 1

        assert result[0].doc_ids == [
            doc.doc_id
        ]

        assert result[0].prompt_version == "v1"

    # Generated claims must not be document evidence.
    claims = extractor.extract_claims(
        "Drug treats disease",
        "q0001"
    )

    assert claims[0].doc_ids == []

    # Check offline extraction cost attribution.
    assert extractor.extract(
        doc, None
    )[0].first_seen_qid is None

    assert calls[-1] == "offline_build"

    assert cost.for_query(
        "offline_build"
    )["gpu_s"] >= 0


def test_ingest_random(monkeypatch):

    docs = [
        Doc("PMID:1", "A", "text"),
        Doc("PMID:2", "B", "text")
    ]

    # Mock document extraction.
    monkeypatch.setattr(
        reverse,
        "extract",
        lambda d, q: [
            Triple(
                A, "indication", B,
                [d.doc_id]
            )
        ]
    )

    kg = KGStore()

    report = reverse.ingest(
        docs + [docs[0]],
        "q0001",
        kg,
        load()
    )

    assert (
        report.added,
        report.corroborated,
        report.promoted
    ) == (1, 0, 1)

    # Temporarily mock Person 1's corpus API.
    data = ModuleType("biorag.data")

    data.corpus = ModuleType(
        "biorag.data.corpus"
    )

    def sample(n, seed):

        assert (n, seed) == (2, 42)

        return docs

    data.corpus.sample = sample

    monkeypatch.setitem(
        sys.modules,
        "biorag.data",
        data
    )

    assert reverse.populate_random(
        KGStore(),
        2,
        42,
        "q0002"
    ) == report

    # Test an experiment with a different threshold.
    cfg = load(
        overrides={
            "kg": {
                "promotion_threshold": 3
            }
        }
    )

    kg = KGStore()

    reverse.ingest(
        docs, "q0003", kg, cfg
    )

    assert kg.size()["trusted"] == 0


def test_layer_stats(tmp_path):

    initial = KGStore()
    final = KGStore()

    seed = Triple(
        A, "indication", B,
        layer="trusted",
        source="primekg"
    )

    initial.add(seed)
    final.add(seed)

    # A relationship supported by two articles.
    final.add(
        Triple(
            B, "drug_effect", C,
            ["PMID:1", "PMID:2"]
        )
    )

    # A relationship supported by only one article.
    final.add(
        Triple(
            C, "indication", A,
            ["PMID:3"]
        )
    )

    row = layer_stats(
        "demo", initial, final
    )

    assert row == {
        "exp_id": "demo",
        "promoted": 1,
        "blocked": 1,
        "learned_total": 1,
        "trusted_total": 2
    }

    path = tmp_path / "layer_stats.csv"

    write_stats(row, path)
    write_stats(row, path)

    # Rerunning an experiment must not duplicate its row.
    with path.open() as f:

        assert len(
            list(csv.DictReader(f))
        ) == 1
