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


def test_shared_dir_holds_llm_cache_and_spend(monkeypatch, tmp_path):
    from biorag.common import llm, paths

    monkeypatch.setenv("BIORAG_DATA", str(tmp_path / "recent"))
    monkeypatch.delenv("BIORAG_SHARED", raising=False)
    assert llm.cache_dir() == tmp_path / "recent" / "llm_cache"
    monkeypatch.setenv("BIORAG_SHARED", str(tmp_path / "base"))
    assert llm.cache_dir() == tmp_path / "base" / "llm_cache" and paths.data_dir() == tmp_path / "recent"


def test_provider_quota_error_fails_fast(monkeypatch):
    import pytest

    from biorag.common import llm

    assert llm._is_quota_error(Exception("Error code: 429 - Your organization has reached its configured "
                                         "enforced spend limit."))
    assert llm._is_quota_error(Exception("insufficient_quota"))
    assert not llm._is_quota_error(Exception("Rate limit reached for requests per min"))
    assert issubclass(llm.BudgetExhausted, llm.LLMError)
    monkeypatch.setattr(llm, "_provider_quota_error", "limit reached")
    monkeypatch.setattr(llm, "_openai_client", object())
    monkeypatch.setattr(llm, "_check_budget", lambda name: None)
    with pytest.raises(llm.BudgetExhausted):
        llm._openai_provider("hi", "openai:gpt-6-luna", 0.0, False)


def test_cache_salt_only_changes_salted_roles(monkeypatch):
    from biorag.common import llm

    monkeypatch.delenv("BIORAG_LLM_SALT", raising=False)
    assert llm._cache_salt("answer") == ""
    monkeypatch.setenv("BIORAG_LLM_SALT", "rep2")
    assert llm._cache_salt("answer") != ""
    assert llm._cache_salt("judge") == "" and llm._cache_salt("extract") == ""
    monkeypatch.setenv("BIORAG_LLM_SALT_ROLES", "answer,judge")
    assert llm._cache_salt("judge") != ""
