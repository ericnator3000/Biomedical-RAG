"""Build the SapBERT concept-name index used by the linker.

    python -m biorag.forward.build_linker_index [--concepts PATH] [--out DIR]

Writes sapbert_index.npy, sapbert_names.parquet and sapbert_meta.json to --out
(default $BIORAG_DATA). The linker reuses the cache until concepts.parquet changes.
"""
from __future__ import annotations

import argparse
import time

from biorag.forward.linker import SapBertEncoder, build_index, data_dir


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--concepts", default=str(data_dir() / "concepts.parquet"))
    ap.add_argument("--out", default=str(data_dir()))
    ap.add_argument("--max-synonyms", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    enc = SapBertEncoder(batch_size=args.batch_size)
    idx = build_index(args.concepts, enc, args.out, args.max_synonyms)
    print(f"indexed {len(idx.names):,} names for {len(idx.preferred):,} concepts "
          f"on {enc.device} in {time.perf_counter() - t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
