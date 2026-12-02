"""RunRecord <-> JSONL (one record per line). Used by every run writer and by P4's evaluate.

Nested Hit, ClaimLabel and Triple objects are stored as plain dicts and rebuilt on read.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

from biorag.common.schema import ClaimLabel, Hit, RunRecord, Triple


def write_records(path: str | Path, records: Iterable[RunRecord]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(asdict(r)) + "\n")


def _record(d: dict) -> RunRecord:
    labels = [ClaimLabel(c["claim"], Triple(**c["triple"]) if c["triple"] else None, c["label"])
              for c in d["claim_labels"]]
    return RunRecord(**{**d, "hits": [Hit(**h) for h in d["hits"]], "claim_labels": labels})


def read_records(path: str | Path) -> list[RunRecord]:
    with open(path, encoding="utf-8") as f:
        return [_record(json.loads(line)) for line in f if line.strip()]
