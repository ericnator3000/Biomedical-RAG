"""The only way any module talks to an LLM. Owned by Person 5.

    complete(prompt, *, role, qid=None, model=None, temperature=0.0, json=False) -> str

- role is one of ROLES. If `model` is None it comes from the active config:
  cfg.llm.<role>_model (set once per process with configure(cfg); the harness does this).
  $BIORAG_LLM_MODEL, when set, overrides every role (e.g. BIORAG_LLM_MODEL=mock).
- Answers are cached on disk under $BIORAG_SHARED (default $BIORAG_DATA)/llm_cache/, keyed by
  sha256(prompt, model, temperature, json). A cache hit costs nothing in money but is
  still logged with its original token counts, so cost curves do not change on reruns.
- Every call logs tokens_in / tokens_out / llm_calls=1 through cost.log(qid, role, ...).
- json=True asks for a single JSON value and returns it as a (validated) JSON string.

Providers are picked by the model name set in cfg.llm.<role>_model:
    "gpt-..." or "openai:<model>"     OpenAI Responses API          pip install openai        OPENAI_API_KEY
    "gemini-..." or "gemini:<model>"  Google Gemini (google-genai)  pip install google-genai  GEMINI_API_KEY
    "claude-..."                      Anthropic Messages API        pip install anthropic     ANTHROPIC_API_KEY
    "mock" / "mock:<anything>"        deterministic offline model (tests, fixture runs, CI)
Use the "openai:" form for OpenAI models not named "gpt-...", or for an OpenAI-compatible
server that implements /v1/responses, via OPENAI_BASE_URL.
Roles can mix providers, e.g. answer_model: gpt-6.1-terra and judge_model: gemini-4-hydrogen.
Register more with register_provider(prefix, fn).
Current model IDs:
    OpenAI  gpt-6.2-astra, gpt-6.2-sol, gpt-6.1-terra, gpt-6-luna (cheapest, high volume)
    Gemini  gemini-4-carbon, gemini-4-neon, gemini-4-argon, gemini-4-hydrogen,
            gemini-3.8-flash, gemini-3.5-flash-lite (cheapest)

Temperature is always part of the cache key. OpenAI receives it; if a model rejects it
(reasoning models may), the call is retried once without it. Gemini (deprecated since
the 3.6 models; future models return 400) and current Claude models reject or ignore
sampling parameters, so it is not sent to them.
"""
from __future__ import annotations

import hashlib
import json as _json
import os
import random
import re
import threading
import time
from pathlib import Path
from typing import Callable

from biorag.common import cost
from biorag.common.paths import shared_dir

ROLES = ("extract", "answer", "judge", "draft")
UNSET_MODELS = {None, "", "TBD"}
MAX_TOKENS = int(os.environ.get("BIORAG_LLM_MAX_TOKENS", "16000"))

# provider fn: (prompt, model, temperature, json) -> (text, tokens_in, tokens_out)
Provider = Callable[[str, str, float, bool], tuple[str, int, int]]


class LLMError(RuntimeError):
    pass


class BudgetExhausted(LLMError):
    """The local cap (BIORAG_LLM_MAX_USD) or the provider account's spend limit is reached: stop, don't retry."""


_provider_quota_error: str | None = None  # set once the provider reports its account limit; later calls fail fast


# --------------------------------------------------------------------------- configuration

_active_cfg = None


def configure(cfg) -> None:
    """Set the config that model_for() reads (call once per run; None resets)."""
    global _active_cfg
    _active_cfg = cfg


def model_for(role: str, cfg=None) -> str:
    if role not in ROLES:
        raise ValueError(f"unknown LLM role {role!r}; expected one of {ROLES}")
    env = os.environ.get("BIORAG_LLM_MODEL")
    if env:
        return env
    if cfg is None:
        cfg = _active_cfg
    if cfg is None:
        from biorag.common import config

        cfg = config.load()
    model = (cfg.get("llm") or {}).get(f"{role}_model")
    if model in UNSET_MODELS:
        raise LLMError(f"llm.{role}_model is not set (got {model!r}); set it in the config "
                       "or export BIORAG_LLM_MODEL=mock for offline runs")
    return str(model)


# --------------------------------------------------------------------------- providers


def _approx_tokens(text: str) -> int:
    return max(1, round(len(text.split()) * 1.3))


def _default_mock(prompt: str, role: str, json: bool) -> str:
    if json:
        return "{}"
    first = " ".join(prompt.split()[:12])
    return f"[mock {role}] {first}"


_mock_handler: Callable[[str, str, bool], str] = _default_mock
_mock_role: str = "answer"  # role of the call in flight; read by the mock


def set_mock(handler: Callable[[str, str, bool], str] | None) -> None:
    """Install fn(prompt, role, json) -> text used by the "mock" model; None restores the default."""
    global _mock_handler
    _mock_handler = handler or _default_mock


def _mock_provider(prompt, model, temperature, json):
    text = _mock_handler(prompt, _mock_role, json)
    return text, _approx_tokens(prompt), _approx_tokens(text)


def _load_env_file() -> None:
    """Read KEY=VALUE lines from the repo's .env (gitignored); real environment variables win."""
    f = Path(__file__).resolve().parents[2] / ".env"
    if not f.exists():
        return
    for line in f.read_text(encoding="utf-8-sig").splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and not key.startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


_anthropic_client = None


def _claude_provider(prompt, model, temperature, json):
    global _anthropic_client
    import anthropic  # optional dependency

    if _anthropic_client is None:
        _load_env_file()
        _anthropic_client = anthropic.Anthropic(max_retries=4)
    kwargs = {}
    if json:
        kwargs["system"] = _JSON_INSTRUCTION
    effort = effort_for(_mock_role)
    if effort:
        kwargs["output_config"] = {"effort": effort}
    resp = _anthropic_client.messages.create(
        model=model,
        max_tokens=MAX_TOKENS,
        messages=[{"role": "user", "content": prompt}],
        **kwargs,
    )
    if resp.stop_reason == "refusal":
        raise LLMError(f"{model} declined the request (request id {resp._request_id})")
    text = "".join(b.text for b in resp.content if b.type == "text")
    return text, resp.usage.input_tokens, resp.usage.output_tokens


# Claude effort per role (adaptive thinking is on by default on Haiku 5.5 / Sonnet 5.5). Extraction is
# high-volume and simple, so it runs at low effort; other roles keep the model default.
# Override with $BIORAG_LLM_EFFORT_<ROLE>, e.g. BIORAG_LLM_EFFORT_ANSWER=low ("default" = model default).
EFFORT = {"extract": "low"}


def effort_for(role: str) -> str | None:
    e = os.environ.get(f"BIORAG_LLM_EFFORT_{role.upper()}", EFFORT.get(role))
    return None if e in (None, "", "default") else e


_JSON_INSTRUCTION = ("Reply with a single valid JSON value and nothing else: "
                     "no prose, no markdown code fences.")
_openai_client = None
_openai_no_temperature: set[str] = set()  # models that rejected the temperature parameter


# Optional OpenAI spending cap: $BIORAG_LLM_MAX_USD (e.g. in .env). The running total over every run is kept
# in $BIORAG_SHARED (default $BIORAG_DATA)/llm_spend.json; once it reaches the cap, new OpenAI calls raise. Cached replies are free.
# Calls already in flight can overshoot slightly. This is local only, not a limit on the key.
OPENAI_PRICES = {"gpt-6-luna": (0.10, 0.50), "gpt-6.1-terra": (1.0, 5.0)}  # USD per 1M input / output tokens
_spend_lock = threading.Lock()


def _max_usd() -> float:
    return float(os.environ.get("BIORAG_LLM_MAX_USD", "0") or 0)


def _retry_locked(fn, tries: int = 50):
    """Run fn, retrying while Windows reports the spend file busy (another process is replacing it)."""
    for i in range(tries):
        try:
            return fn()
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(0.05 + random.random() * 0.1)


def spent_usd() -> float:
    f = shared_dir() / "llm_spend.json"
    return _retry_locked(lambda: float(_json.loads(f.read_text(encoding="utf-8"))["usd"]) if f.exists() else 0.0)


def _check_budget(name: str) -> None:
    cap = _max_usd()
    if cap <= 0:
        return
    if name not in OPENAI_PRICES:
        raise LLMError(f"BIORAG_LLM_MAX_USD is set but {name!r} has no entry in llm.OPENAI_PRICES")
    with _spend_lock:
        spent = spent_usd()
    if spent >= cap:
        raise BudgetExhausted(f"OpenAI spending cap reached: ${spent:.2f} of ${cap:.2f} (BIORAG_LLM_MAX_USD)")


def _add_spend(name: str, tokens_in: int, tokens_out: int) -> None:
    if _max_usd() <= 0:
        return
    p_in, p_out = OPENAI_PRICES[name]
    with _spend_lock:
        usd = spent_usd() + (tokens_in * p_in + tokens_out * p_out) / 1e6
        f = shared_dir() / "llm_spend.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(_json.dumps({"usd": usd}), encoding="utf-8")
        _retry_locked(lambda: os.replace(tmp, f))


def _bare(model: str, prefix: str) -> str:
    return model[len(prefix):] if model.startswith(prefix) else model


def _openai_provider(prompt, model, temperature, json):
    global _openai_client, _provider_quota_error
    import openai  # optional dependency

    if _openai_client is None:
        _load_env_file()
        _openai_client = openai.OpenAI(max_retries=4, timeout=300)  # OPENAI_API_KEY, OPENAI_BASE_URL
    name = _bare(model, "openai:")
    _check_budget(name)
    if _provider_quota_error:
        raise BudgetExhausted(_provider_quota_error)
    kwargs = {}
    if json:
        # JSON mode requires the word "JSON" in the instructions or input
        kwargs["instructions"] = _JSON_INSTRUCTION
        kwargs["text"] = {"format": {"type": "json_object"}}
    if name not in _openai_no_temperature:
        kwargs["temperature"] = temperature
    try:
        _throttle()
        resp = _openai_client.responses.create(model=name, input=prompt, **kwargs)
    except openai.RateLimitError as e:
        if _is_quota_error(e):
            _provider_quota_error = f"OpenAI account spend limit / quota reached: {e}"
            raise BudgetExhausted(_provider_quota_error) from e
        raise
    except openai.BadRequestError as e:
        if "temperature" not in str(e) or "temperature" not in kwargs:
            raise
        _openai_no_temperature.add(name)
        kwargs.pop("temperature")
        resp = _openai_client.responses.create(model=name, input=prompt, **kwargs)
    usage = resp.usage
    if usage:
        _add_spend(name, usage.input_tokens, usage.output_tokens)
    text = resp.output_text
    if not text:
        raise LLMError(f"{name} returned no text (status {getattr(resp, 'status', None)!r})")
    # output_tokens includes reasoning tokens, which are billed as output
    return text, (usage.input_tokens if usage else 0), (usage.output_tokens if usage else 0)


def _is_quota_error(e: Exception) -> bool:
    """A 429 that waiting won't fix: the account's spend limit or quota (not a per-minute rate limit)."""
    msg = str(e).lower()
    return "insufficient_quota" in msg or "spend limit" in msg or "exceeded your current quota" in msg


_gemini_client = None

# Optional client-side throttle for free tiers: $BIORAG_LLM_RPM requests per minute across all threads.
_throttle_lock = threading.Lock()
_next_slot = 0.0


def _throttle() -> None:
    global _next_slot
    rpm = float(os.environ.get("BIORAG_LLM_RPM", "0") or 0)
    if rpm <= 0:
        return
    with _throttle_lock:
        now = time.monotonic()
        wait = _next_slot - now
        _next_slot = max(now, _next_slot) + 60.0 / rpm
    if wait > 0:
        time.sleep(wait)


def _gemini_retryable(e: Exception) -> bool:
    return getattr(e, "code", None) in (429, 500, 502, 503, 504)


def _with_retries(call, retryable, attempts: int = 8):
    """Throttle, then retry rate-limit / server errors with exponential backoff (2 s .. 120 s)."""
    for i in range(attempts):
        _throttle()
        try:
            return call()
        except Exception as e:  # noqa: BLE001 - re-raised unless retryable
            if i == attempts - 1 or not retryable(e):
                raise
            time.sleep(min(120.0, 2.0 * 2 ** i))


def _gemini_provider(prompt, model, temperature, json):
    global _gemini_client
    from google import genai  # optional dependency: google-genai
    from google.genai import types

    if _gemini_client is None:
        _load_env_file()
        _gemini_client = genai.Client()  # GEMINI_API_KEY (or GOOGLE_API_KEY)
    name = _bare(model, "gemini:")
    config = types.GenerateContentConfig(  # no temperature: deprecated on Gemini
        response_mime_type="application/json" if json else None,
        system_instruction=_JSON_INSTRUCTION if json else None,
    )
    resp = _with_retries(lambda: _gemini_client.models.generate_content(model=name, contents=prompt, config=config),
                         _gemini_retryable)
    text = resp.text
    if text is None:
        raise LLMError(f"{name} returned no text (blocked or empty response)")
    u = resp.usage_metadata
    tokens_in = (u.prompt_token_count or 0) if u else 0
    # thinking tokens are billed as output
    tokens_out = ((u.candidates_token_count or 0) + (u.thoughts_token_count or 0)) if u else 0
    return text, tokens_in, tokens_out


_providers: dict[str, Provider] = {
    "mock": _mock_provider,
    "claude-": _claude_provider,
    "gpt-": _openai_provider,
    "openai:": _openai_provider,
    "gemini-": _gemini_provider,
    "gemini:": _gemini_provider,
}


def register_provider(prefix: str, fn: Provider) -> None:
    """Route models whose name starts with `prefix` to fn (longest prefix wins)."""
    _providers[prefix] = fn


def _provider(model: str) -> Provider:
    for prefix in sorted(_providers, key=len, reverse=True):
        if model == prefix or model.startswith(prefix if prefix.endswith(("-", ":")) else prefix + ":"):
            return _providers[prefix]
    raise LLMError(f"no provider for model {model!r}; known prefixes: {sorted(_providers)}")


# --------------------------------------------------------------------------- JSON handling

_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.S)


def clean_json(text: str) -> str:
    """Strip code fences / surrounding prose and return compact, valid JSON text."""
    m = _FENCE.match(text)
    if m:
        text = m.group(1)
    try:
        return _json.dumps(_json.loads(text))
    except ValueError:
        pass
    # fall back to the outermost {...} or [...] span
    starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
    if starts:
        s = min(starts)
        e = max(text.rfind("}"), text.rfind("]"))
        if e > s:
            try:
                return _json.dumps(_json.loads(text[s:e + 1]))
            except ValueError:
                pass
    raise LLMError(f"model did not return valid JSON: {text[:200]!r}")


# --------------------------------------------------------------------------- disk cache


def cache_enabled() -> bool:
    return os.environ.get("BIORAG_LLM_CACHE", "1") != "0"


def cache_dir() -> Path:
    return shared_dir() / "llm_cache"


def _cache_salt(role: str) -> str:
    """Repeat runs: $BIORAG_LLM_SALT (e.g. "rep2") gives the roles in $BIORAG_LLM_SALT_ROLES (default: answer) fresh
    cache entries, so a rerun samples new answers instead of replaying cached ones. Unset: no salt, keys unchanged."""
    salt = os.environ.get("BIORAG_LLM_SALT", "")
    roles = os.environ.get("BIORAG_LLM_SALT_ROLES", "answer").split(",")
    return f"\x00salt={salt}" if salt and role in roles else ""


def cache_key(prompt: str, model: str, temperature: float, json: bool) -> str:
    payload = _json.dumps([prompt, model, float(temperature), bool(json)], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _cache_file(key: str) -> Path:
    return cache_dir() / key[:2] / f"{key}.json"


def _cache_get(key: str) -> dict | None:
    f = _cache_file(key)
    if not f.exists():
        return None
    try:
        return _json.loads(f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None  # corrupt/partial entry: recompute


def _cache_put(key: str, entry: dict) -> None:
    f = _cache_file(key)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(_json.dumps(entry, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, f)


# --------------------------------------------------------------------------- public API


def complete(prompt: str, *, role: str, qid: str | None = None, model: str | None = None,
             temperature: float = 0.0, json: bool = False) -> str:
    global _mock_role
    if role not in ROLES:
        raise ValueError(f"unknown LLM role {role!r}; expected one of {ROLES}")
    model = model or model_for(role)
    provider = _provider(model)
    is_mock = provider is _mock_provider
    use_cache = cache_enabled() and not is_mock

    key = cache_key(prompt + _cache_salt(role), model, temperature, json)
    if use_cache and (hit := _cache_get(key)) is not None:
        cost.log(qid, role, tokens_in=hit.get("tokens_in", 0), tokens_out=hit.get("tokens_out", 0),
                 llm_calls=1)
        return hit["text"]

    _mock_role = role
    last_err = None
    for attempt in range(3):  # SDK retries transport errors; this covers bad JSON
        text, t_in, t_out = provider(prompt, model, temperature, json)
        cost.log(qid, role, tokens_in=t_in, tokens_out=t_out, llm_calls=1)
        if not json:
            break
        try:
            text = clean_json(text)
            break
        except LLMError as e:
            last_err = e
            if is_mock:
                raise
            time.sleep(0.5 * (attempt + 1))
    else:
        raise last_err

    if use_cache:
        _cache_put(key, {"text": text, "model": model, "tokens_in": t_in, "tokens_out": t_out})
    return text
