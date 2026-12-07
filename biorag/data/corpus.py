"""Corpus API (spec Person 1 item 2) over $BIORAG_DATA/corpus.parquet.

    get(doc_id) -> Doc | None     ids() -> list[str]     sample(n, seed) -> list[Doc]

corpus.parquet has one row per Doc (doc_id, title, text, year): "PMID:<n>" abstracts and
"PMC<n>#p<i>" paragraph windows of PMC articles. The table is loaded once per process.
"""
from __future__ import annotations

import random
from pathlib import Path

from biorag.common.paths import data_path
from biorag.common.schema import Doc

CORPUS_FILE = "corpus.parquet"

_table = None
_row: dict[str, int] | None = None
_ids: list[str] | None = None
_loaded_from: Path | None = None


def _load():
    global _table, _row, _ids, _loaded_from
    path = data_path(CORPUS_FILE)
    if _table is None or _loaded_from != path:
        import pyarrow.parquet as pq

        _table = pq.read_table(path, columns=["doc_id", "title", "text", "year"])
        _ids = _table.column("doc_id").to_pylist()
        _row = {d: i for i, d in enumerate(_ids)}
        _loaded_from = path
    return _table


def reset() -> None:
    """Forget the loaded table (tests switch $BIORAG_DATA between fixtures)."""
    global _table, _row, _ids, _loaded_from
    _table = _row = _ids = _loaded_from = None


def _doc(i: int) -> Doc:
    t = _table
    year = t.column("year")[i].as_py()
    return Doc(t.column("doc_id")[i].as_py(), t.column("title")[i].as_py() or "",
               t.column("text")[i].as_py() or "", int(year) if year is not None else None)


def get(doc_id: str) -> Doc | None:
    """The Doc with this ID, or None if it is not in the corpus."""
    _load()
    i = _row.get(doc_id)
    return None if i is None else _doc(i)


def ids() -> list[str]:
    """Every doc_id in the corpus, in file order."""
    _load()
    return list(_ids)


def sample(n: int, seed: int) -> list[Doc]:
    """n docs drawn uniformly at random without replacement; the same seed gives the same docs."""
    _load()
    n = min(int(n), len(_ids))
    return [_doc(i) for i in sorted(random.Random(seed).sample(range(len(_ids)), n))]
