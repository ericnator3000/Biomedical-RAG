"""Download the built data files from the team Google Drive into $BIORAG_DATA (default data_local/).

    python -m biorag.data.fetch_data [--folder <Drive folder URL or ID>] [--only seed_kg.parquet ...]

The folder (or $BIORAG_DRIVE_FOLDER) must be shared as "anyone with the link" and hold the files
in REQUIRED / OPTIONAL at its top level (bm25/ as a subfolder). Existing files are skipped, so a
rerun only fetches what is missing. Needs `pip install gdown`.
"""
from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

from biorag.common.paths import data_dir

REQUIRED = ["corpus.parquet", "concepts.parquet", "relations.json", "seed_kg.parquet",
            "dense.npy", "dense_ids.json", "bm25"]
OPTIONAL = ["full_kg.parquet", "full_kg_docs.json", "sapbert_index.npy", "sapbert_names.parquet",
            "sapbert_meta.json"]


def main(argv=None) -> None:
    import gdown

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folder", default=os.environ.get("BIORAG_DRIVE_FOLDER"))
    ap.add_argument("--only", nargs="*", help="fetch just these names")
    a = ap.parse_args(argv)
    if not a.folder:
        raise SystemExit("give --folder <Drive folder URL or ID> or set $BIORAG_DRIVE_FOLDER")
    url = a.folder if a.folder.startswith("http") else f"https://drive.google.com/drive/folders/{a.folder}"
    out = Path(data_dir())
    out.mkdir(parents=True, exist_ok=True)
    wanted = a.only or REQUIRED + OPTIONAL
    missing = [n for n in wanted if not (out / n).exists()]
    if not missing:
        print(f"everything already in {out}")
        return

    with tempfile.TemporaryDirectory(dir=out) as tmp:
        # list the folder, then download only the missing entries
        files = gdown.download_folder(url, output=tmp, skip_download=True, quiet=True) or []
        for f in files:
            rel = Path(f.path)
            top = rel.parts[0]
            if top not in missing:
                continue
            dest = Path(tmp) / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            gdown.download(id=f.id, output=str(dest), quiet=False)
        for name in missing:
            src = Path(tmp) / name
            if src.exists():
                shutil.move(str(src), str(out / name))
                print(f"fetched {name}")
            elif name in REQUIRED:
                print(f"WARNING: {name} is not in the Drive folder")


if __name__ == "__main__":
    main()
