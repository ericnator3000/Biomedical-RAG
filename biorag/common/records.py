"""RunRecord <-> JSON lines. Owned by Person 5.

runs/<exp_id>/records.jsonl holds one RunRecord per line (dataclasses.asdict form).
Writers (the harness, P4's baselines) use RecordWriter; readers (P4's evaluate) use
read_records, which rebuilds the dataclasses.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from biorag.common.schema import ClaimLabel, Hit, RunRecord, Triple


def record_to_dict(r: RunRecord) -> dict:
    return asdict(r)


def record_from_dict(d: dict) -> RunRecord:
    d = dict(d)
    d["hits"] = [Hit(**h) for h in d.get("hits", [])]
    d["claim_labels"] = [
        ClaimLabel(c["claim"], Triple(**c["triple"]) if c.get("triple") else None, c["label"])
        for c in d.get("claim_labels", [])
    ]
    return RunRecord(**d)


def read_records(path) -> list[RunRecord]:
    with open(path, encoding="utf-8") as f:
        return [record_from_dict(json.loads(line)) for line in f if line.strip()]


class RecordWriter:
    """Append RunRecords to a JSONL file, flushing after each so a crash keeps prior lines."""

    def __init__(self, path, mode: str = "w"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._f = open(path, mode, encoding="utf-8")

    def write(self, r: RunRecord) -> None:
        self._f.write(json.dumps(record_to_dict(r), ensure_ascii=False) + "\n")
        self._f.flush()

    def close(self) -> None:
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def write_records(path, records) -> None:
    """Write all records at once (P4's helper)."""
    with RecordWriter(path) as w:
        for r in records:
            w.write(r)
