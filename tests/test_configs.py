"""Person 5: every experiment config loads, validates and is named after its exp_id."""
from pathlib import Path

import pytest

from biorag.common import config
from biorag.pipeline.run import validate

CONFIGS = sorted((Path(__file__).resolve().parents[1] / "configs").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_config_is_valid(path):
    cfg = config.load(path)
    validate(cfg)
    assert cfg.exp_id == path.stem


def test_exp_ids_are_unique():
    ids = [config.load(p).exp_id for p in CONFIGS]
    assert len(ids) == len(set(ids))
