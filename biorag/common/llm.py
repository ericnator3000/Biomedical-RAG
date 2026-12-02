"""The only way any module talks to an LLM. Owned by Person 5.

    complete(prompt, *, role, qid=None, model=None, temperature=0.0, json=False) -> str

- role is one of ROLES. If `model` is None it comes from the active config:
  cfg.llm.<role>_model (set once per process with configure(cfg); the harness does this).
  $BIORAG_LLM_MODEL, when set, overrides every role (e.g. BIORAG_LLM_MODEL=mock).
- Answers are cached on disk under $BIORAG_DATA/llm_cache/, keyed by
  sha256(prompt, model, temperature, json). A cache hit costs nothing in money but is
  still logged with its original token counts, so cost curves do not change on reruns.
- Every call logs tokens_in / tokens_out / llm_calls=1 through cost.log(qid, role, ...).
- json=True asks for a single JSON value and returns it as a (validated) JSON string.

Providers are picked by model name:
    "mock" / "mock:<anything>"   deterministic offline model (tests, fixture runs, CI)
    "claude-..."                 Anthropic Messages API (pip install anthropic)
Register more with register_provider(prefix, fn).

Note on temperature: current Claude models reject sampling parameters, so it is part of
the cache key but not sent to Claude.
"""
from __future__ import annotations

import hashlib
import json as _json
import os
import re
import time
from pathlib import Path
from typing import Callable

from biorag.common import cost
from biorag.common.paths import data_dir

ROLES = ("extract", "answer", "judge", "draft")
UNSET_MODELS = {None, "", "TBD"}
MAX_TOKENS = int(os.environ.get("BIORAG_LLM_MAX_TOKENS", "16000"))

# provider fn: (prompt, model, temperature, json) -> (text, tokens_in, tokens_out)
Provider = Callable[[str, str, float, bool], tuple[str, int, int]]


class LLMError(RuntimeError):
    pass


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


_anthropic_client = None


def _claude_provider(prompt, model, temperature, json):
    global _anthropic_client
    import anthropic  # optional dependency

    if _anthropic_client is None:
        _anthropic_client = anthropic.Anthropic(max_retries=4)
    kwargs = {}
    if json:
        kwargs["system"] = ("Reply with a single valid JSON value and nothing else: "
                            "no prose, no markdown code fences.")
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


_providers: dict[str, Provider] = {"mock": _mock_provider, "claude-": _claude_provider}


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
    return data_dir() / "llm_cache"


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

    key = cache_key(prompt, model, temperature, json)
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
