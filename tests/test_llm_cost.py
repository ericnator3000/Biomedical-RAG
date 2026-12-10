"""Person 5: llm.py, cost.py, records.py, paths.py and the contract stubs."""
import importlib
import json
import threading

import pytest

from biorag.common import config, cost, llm, paths
from biorag.common.records import RecordWriter, read_records
from biorag.common.schema import ClaimLabel, Hit, RunRecord, Triple


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("BIORAG_DATA", str(tmp_path))
    monkeypatch.delenv("BIORAG_LLM_MODEL", raising=False)
    cost.reset()
    llm.configure(None)
    llm.set_mock(None)
    yield
    llm.configure(None)
    llm.set_mock(None)


def _fake_provider(calls, reply="hello"):
    def fn(prompt, model, temperature, json):
        calls.append(prompt)
        return reply, 7, 3
    return fn


# --------------------------------------------------------------------------- llm


def test_model_comes_from_config_role():
    cfg = config.load(overrides={"llm": {"answer_model": "mock", "judge_model": "mock:judge"}})
    assert llm.model_for("answer", cfg) == "mock"
    assert llm.model_for("judge", cfg) == "mock:judge"


def test_unset_model_raises_and_env_override_wins(monkeypatch):
    monkeypatch.delenv("BIORAG_LLM_MODEL", raising=False)
    with pytest.raises(llm.LLMError, match="answer_model"):
        llm.model_for("answer", config.load(overrides={"llm": {"answer_model": "TBD"}}))
    assert llm.model_for("answer", config.load()) == "gpt-6-luna"  # default.yaml
    monkeypatch.setenv("BIORAG_LLM_MODEL", "mock")
    assert llm.model_for("answer", config.load()) == "mock"


def test_unknown_role_rejected():
    with pytest.raises(ValueError):
        llm.complete("x", role="summarize", model="mock")


def test_mock_logs_nonzero_cost_and_is_deterministic():
    a = llm.complete("what treats diabetes", role="answer", qid="q0001", model="mock")
    b = llm.complete("what treats diabetes", role="answer", qid="q0001", model="mock")
    assert a == b
    c = cost.for_query("q0001")
    assert c["llm_calls"] == 2 and c["tokens_in"] > 0 and c["tokens_out"] > 0


def test_set_mock_sees_role_and_json():
    seen = []
    llm.set_mock(lambda p, role, js: (seen.append((role, js)), '{"ok": true}')[1])
    out = llm.complete("p", role="judge", model="mock", json=True)
    assert json.loads(out) == {"ok": True} and seen == [("judge", True)]


def test_disk_cache_hit_skips_provider_but_logs_original_tokens():
    calls = []
    llm.register_provider("fake-", _fake_provider(calls))
    for _ in range(2):
        assert llm.complete("same prompt", role="extract", qid="q0002", model="fake-1") == "hello"
    assert len(calls) == 1
    assert cost.for_query("q0002") == {"tokens_in": 14, "tokens_out": 6, "gpu_s": 0.0, "llm_calls": 2}
    assert list((paths.data_dir() / "llm_cache").rglob("*.json"))


def test_cache_key_separates_model_temperature_and_json():
    k = llm.cache_key("p", "m", 0.0, False)
    assert k != llm.cache_key("p", "m2", 0.0, False)
    assert k != llm.cache_key("p", "m", 0.5, False)
    assert k != llm.cache_key("p", "m", 0.0, True)


def test_cache_can_be_disabled(monkeypatch):
    monkeypatch.setenv("BIORAG_LLM_CACHE", "0")
    calls = []
    llm.register_provider("fake-", _fake_provider(calls))
    llm.complete("p", role="answer", model="fake-1")
    llm.complete("p", role="answer", model="fake-1")
    assert len(calls) == 2


@pytest.mark.parametrize("raw,expected", [
    ('{"a": 1}', {"a": 1}),
    ('```json\n[1, 2]\n```', [1, 2]),
    ('Sure! Here it is: {"a": [1]} hope that helps', {"a": [1]}),
])
def test_clean_json(raw, expected):
    assert json.loads(llm.clean_json(raw)) == expected


def test_json_retries_on_bad_output_then_succeeds():
    replies = iter(["not json", '{"x": 1}'])
    llm.register_provider("flaky-", lambda p, m, t, j: (next(replies), 1, 1))
    assert json.loads(llm.complete("p", role="extract", model="flaky-1", json=True)) == {"x": 1}


def test_unknown_provider():
    with pytest.raises(llm.LLMError, match="no provider"):
        llm.complete("p", role="answer", model="llama-3")


# --------------------------------------------------------------------------- cost


def test_cost_by_role_total_and_threads():
    def work():
        for _ in range(500):
            cost.log("q1", "extract", tokens_in=1, llm_calls=1)
    ts = [threading.Thread(target=work) for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    cost.log("q1", "answer", tokens_out=5)
    assert cost.for_query("q1")["tokens_in"] == 2000
    assert cost.by_role("q1")["answer"]["tokens_out"] == 5
    assert cost.total()["llm_calls"] == 2000
    assert cost.for_query("never") == {"tokens_in": 0, "tokens_out": 0, "gpu_s": 0.0, "llm_calls": 0}


def test_cost_dump_load_roundtrip(tmp_path):
    cost.log("offline_build", "extract", tokens_in=10, llm_calls=2)
    cost.log(None, "draft", tokens_out=3)
    cost.dump(tmp_path / "c.json")
    cost.reset()
    cost.load(tmp_path / "c.json")
    assert cost.for_query("offline_build")["tokens_in"] == 10
    assert cost.for_query(None)["tokens_out"] == 3


# --------------------------------------------------------------------------- records / paths


def test_records_roundtrip(tmp_path):
    r = RunRecord("q0001", 0, "e", "h", [Hit("PMID:1", 1.0, "bm25")], "ans",
                  [ClaimLabel("a b c", Triple("UMLS:C1", "indication", "UMLS:C2"), "graph"),
                   ClaimLabel("x", None, "unsupported")],
                  {"trusted": 1, "learned": 0}, cost.for_query("q0001"))
    with RecordWriter(tmp_path / "r.jsonl") as w:
        w.write(r)
    assert read_records(tmp_path / "r.jsonl") == [r]


def test_data_path_resolution(tmp_path):
    assert paths.data_path("seed_kg.parquet") == tmp_path / "seed_kg.parquet"
    assert paths.data_path(tmp_path / "abs.parquet") == tmp_path / "abs.parquet"


# --------------------------------------------------------------------------- stubs


@pytest.mark.parametrize("mod,names", [
    ("biorag.data.corpus", ["get", "ids", "sample"]),
    ("biorag.data.retrieval", ["bm25_search", "dense_search", "encode_query"]),
    ("biorag.kg.store", ["KGStore"]),
    ("biorag.kg.extractor", ["extract", "extract_claims", "PROMPT_VERSION"]),
    ("biorag.kg.cache", ["coverage"]),
    ("biorag.kg.reverse", ["ingest", "populate_random"]),
    ("biorag.eval.benchmark", ["load_benchmark"]),
    ("biorag.eval.baselines", ["run_no_retrieval", "run_bm25"]),
    ("biorag.eval.metrics", ["evaluate"]),
])
def test_every_contract_is_importable(mod, names):
    m = importlib.import_module(mod)
    for n in names:
        assert hasattr(m, n), f"{mod}.{n}"


# --------------------------------------------------------------------------- OpenAI / Gemini


class _FakeOpenAI:
    """Mimics openai.OpenAI().responses.create."""

    def __init__(self, reply="hi", reject_temperature=False):
        self.calls, self.reply, self.reject = [], reply, reject_temperature
        self.responses = self

    def create(self, **kw):
        import openai
        from types import SimpleNamespace as NS
        self.calls.append(kw)
        if self.reject and "temperature" in kw:
            e = openai.BadRequestError.__new__(openai.BadRequestError)
            Exception.__init__(e, "Unsupported parameter: 'temperature' is not supported with this model.")
            raise e
        return NS(output_text=self.reply, status="completed", usage=NS(input_tokens=11, output_tokens=4))


class _FakeGemini:
    """Mimics google.genai.Client().models.generate_content."""

    def __init__(self, reply="hi"):
        self.calls, self.reply = [], reply
        self.models = self

    def generate_content(self, *, model, contents, config):
        from types import SimpleNamespace as NS
        self.calls.append({"model": model, "contents": contents, "config": config})
        return NS(text=self.reply, usage_metadata=NS(prompt_token_count=9, candidates_token_count=2,
                                                     thoughts_token_count=5))


@pytest.mark.parametrize("model,sent", [("gpt-6-luna", "gpt-6-luna"), ("openai:gpt-6.2-sol", "gpt-6.2-sol")])
def test_openai_provider(monkeypatch, model, sent):
    pytest.importorskip("openai")
    fake = _FakeOpenAI(reply='```json\n{"a": 1}\n```')
    monkeypatch.setattr(llm, "_openai_client", fake)
    out = llm.complete("extract this", role="extract", qid="q1", model=model, json=True)
    assert json.loads(out) == {"a": 1}
    call = fake.calls[0]
    assert call["model"] == sent and call["input"] == "extract this" and call["temperature"] == 0.0
    assert call["text"] == {"format": {"type": "json_object"}}
    assert "JSON" in call["instructions"]  # JSON mode needs the word in the request
    assert cost.for_query("q1") == {"tokens_in": 11, "tokens_out": 4, "gpu_s": 0.0, "llm_calls": 1}


def test_openai_retries_without_temperature_when_rejected(monkeypatch):
    pytest.importorskip("openai")
    fake = _FakeOpenAI(reject_temperature=True)
    monkeypatch.setattr(llm, "_openai_client", fake)
    monkeypatch.setattr(llm, "_openai_no_temperature", set())
    assert llm.complete("p", role="answer", model="gpt-6.2-astra") == "hi"
    assert llm.complete("p2", role="answer", model="gpt-6.2-astra") == "hi"
    assert ["temperature" in c for c in fake.calls] == [True, False, False]  # remembered


@pytest.mark.parametrize("model,sent", [("gemini-4-hydrogen", "gemini-4-hydrogen"),
                                        ("gemini:gemini-3.8-flash", "gemini-3.8-flash")])
def test_gemini_provider(monkeypatch, model, sent):
    pytest.importorskip("google.genai")
    fake = _FakeGemini(reply='{"supported": true}')
    monkeypatch.setattr(llm, "_gemini_client", fake)
    out = llm.complete("judge this", role="judge", qid="q2", model=model, json=True)
    assert json.loads(out) == {"supported": True}
    call = fake.calls[0]
    assert call["model"] == sent and call["contents"] == "judge this"
    assert call["config"].response_mime_type == "application/json"
    assert call["config"].temperature is None  # deprecated on Gemini, never sent
    # thinking tokens count as output
    assert cost.for_query("q2") == {"tokens_in": 9, "tokens_out": 7, "gpu_s": 0.0, "llm_calls": 1}


def test_gemini_plain_text_has_no_json_mode(monkeypatch):
    pytest.importorskip("google.genai")
    fake = _FakeGemini(reply="Metformin.")
    monkeypatch.setattr(llm, "_gemini_client", fake)
    assert llm.complete("q", role="answer", model="gemini-3.5-flash-lite") == "Metformin."
    assert fake.calls[0]["config"].response_mime_type is None


def test_roles_can_mix_providers(monkeypatch):
    cfg = config.load(overrides={"llm": {"answer_model": "gpt-6.1-terra", "judge_model": "gemini-4-hydrogen"}})
    assert llm._provider(llm.model_for("answer", cfg)) is llm._openai_provider
    assert llm._provider(llm.model_for("judge", cfg)) is llm._gemini_provider


def test_openai_spending_cap(tmp_path, monkeypatch):
    monkeypatch.setenv("BIORAG_DATA", str(tmp_path))
    monkeypatch.setenv("BIORAG_LLM_MAX_USD", "1")
    llm._check_budget("gpt-6-luna")
    llm._add_spend("gpt-6.1-terra", 500_000, 100_000)  # $0.50 + $0.50
    assert llm.spent_usd() == pytest.approx(1.0)
    with pytest.raises(llm.LLMError, match="cap reached"):
        llm._check_budget("gpt-6-luna")
    with pytest.raises(llm.LLMError, match="no entry"):
        llm._check_budget("gpt-unknown")
