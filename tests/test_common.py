from biorag.common import config, cost
from biorag.common.schema import *  # noqa: F401,F403
from biorag.common.schema import Triple, article_id


def test_default_config_loads():
    cfg = config.load()
    assert cfg.forward.k == 10
    assert cfg.forward.strategy in {"naive", "append", "rrf", "ppr"}
    assert cfg.kg.promotion_threshold == 2


def test_overrides_merge():
    cfg = config.load(overrides={"forward": {"strategy": "rrf"}})
    assert cfg.forward.strategy == "rrf" and cfg.forward.k == 10


def test_triple_key_and_article_id():
    t = Triple("UMLS:C1", "indication", "UMLS:C2")
    assert t.key == ("UMLS:C1", "indication", "UMLS:C2")
    assert article_id("PMC123#p4") == "PMC123"
    assert article_id("PMID:9") == "PMID:9"


def test_cost_stub():
    cost.reset()
    cost.log("q0001", "answer", tokens_in=5, llm_calls=1)
    with cost.timer("q0001", "forward"):
        pass
    c = cost.for_query("q0001")
    assert c["tokens_in"] == 5 and c["llm_calls"] == 1 and c["gpu_s"] >= 0
