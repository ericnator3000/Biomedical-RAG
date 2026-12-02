import json

import pytest

from biorag.common.schema import Question
from biorag.eval.benchmark import build_qrels, load_benchmark, validate, write_questions

CHAIN = ["UMLS:C1", "indication_rev", "UMLS:C2", "drug_effect", "UMLS:C3"]


def question(qid, idx, gold=("PMID:1",), chain=CHAIN):
    return Question(qid, "?", "a", [], list(gold), chain, "t", idx)


def test_load_benchmark_orders_and_renumbers_streams(tmp_path):
    write_questions([question("q0001", 1), question("q0002", 0), question("q0003", 2)], tmp_path)
    (tmp_path / "streams.json").write_text(json.dumps({"shuffled": ["q0003", "q0001", "q0002"]}))
    assert [q.qid for q in load_benchmark(bench_dir=tmp_path)] == ["q0002", "q0001", "q0003"]
    shuffled = load_benchmark("shuffled", tmp_path)
    assert [(q.qid, q.stream_idx) for q in shuffled] == [("q0003", 0), ("q0001", 1), ("q0002", 2)]


def test_build_qrels_collapses_chunks_to_articles():
    assert build_qrels([question("q0001", 0, gold=["PMC3#p1", "PMC3#p2", "PMID:4"])]) == {
        "q0001": {"PMC3": 1, "PMID:4": 1}}


def test_validate_lists_every_problem():
    corpus = ["PMID:1", "PMC2#p0"]
    relations = ["indication", "drug_effect"]
    validate([question("q0001", 0, gold=["PMID:1", "PMC2"])], corpus, relations)  # chunk IDs satisfy article gold
    with pytest.raises(ValueError) as e:
        validate([question("q0002", 0, gold=["PMID:9"]),
                  question("q0003", 1, chain=["UMLS:C1", "complication", "UMLS:C2"]),
                  question("q0003", 2)], corpus, relations)
    msg = str(e.value)
    assert "q0002" in msg and "q0003: malformed" in msg and "q0003: duplicate" in msg
