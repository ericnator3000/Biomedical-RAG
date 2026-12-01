"""Experiment config loading. Owned by Person 5.

load(path) returns a nested dict with attribute access (cfg.forward.k), merged over
configs/default.yaml so every run sees the same defaults.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


class Config(dict):
    """dict with attribute access; nested dicts become Config too."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        for k, v in self.items():
            if isinstance(v, dict) and not isinstance(v, Config):
                self[k] = Config(v)

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(name) from e

    def __setattr__(self, name, value):
        self[name] = Config(value) if isinstance(value, dict) and not isinstance(value, Config) else value


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load(path: str | Path | None = None, overrides: dict | None = None) -> Config:
    with open(DEFAULT_PATH, encoding="utf-8") as f:
        base = yaml.safe_load(f) or {}
    if path is not None and Path(path).resolve() != DEFAULT_PATH:
        with open(path, encoding="utf-8") as f:
            base = _merge(base, yaml.safe_load(f) or {})
    if overrides:
        base = _merge(base, overrides)
    return Config(base)


def config_hash(cfg: dict) -> str:
    return hashlib.sha1(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]
