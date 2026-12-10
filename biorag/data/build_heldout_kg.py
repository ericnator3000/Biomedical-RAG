"""Seed KG without the benchmark's own facts: seed_kg_heldout.parquet (configs heldout, heldout_pop_none).

    python -m biorag.data.build_heldout_kg [--bench bench_v2]

Benchmark questions are 2-hop chains taken from the seed KG, so with the full seed the answer can be read
straight from the graph. This drops every edge, of any relation and in either direction, between the two
concepts of each hop, so a run can only get those facts from documents or the LLM's own knowledge.
"""
from __future__ import annotations

import argparse
from typing import Iterable

from biorag.common.paths import data_dir
from biorag.common.schema import Question


def hop_pairs(questions: Iterable[Question]) -> set[tuple[str, str]]:
    """Unordered (sorted) concept pairs joined by a hop of some question."""
    return {tuple(sorted((a, b))) for q in questions for a, b in zip(q.hop_chain[::2], q.hop_chain[2::2])}


def drop_pairs(table, pairs: set[tuple[str, str]]):
    keep = [tuple(sorted(p)) not in pairs
            for p in zip(table.column("head").to_pylist(), table.column("tail").to_pylist())]
    return table.filter(keep)


def main(argv=None) -> None:
    import pyarrow.parquet as pq

    from biorag.eval.benchmark import read_questions

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", default="bench_v2")
    ap.add_argument("--out", default="seed_kg_heldout.parquet", help="file name in the data directory")
    a = ap.parse_args(argv)
    questions = read_questions(a.bench)
    pairs = hop_pairs(questions)
    seed = pq.read_table(data_dir() / "seed_kg.parquet")
    out = drop_pairs(seed, pairs)
    pq.write_table(out, data_dir() / a.out, row_group_size=200_000)
    print(f"{a.out}: {len(out)} triples ({len(seed) - len(out)} removed for "
          f"{len(pairs)} concept pairs, {len(questions)} questions)")


if __name__ == "__main__":
    main()
