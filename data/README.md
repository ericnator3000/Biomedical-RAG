# Data (Person 1)

Small files are in git. Large files stay in the team Google Drive folder
("cmsc723 project files") and go under `$BIORAG_DATA` (default `data_local/`, gitignored).

## In git

| file | what |
| --- | --- |
| `sample.jsonl` | corpus sample, same record format as `corpus.jsonl` (`pmid`, `pmcid`, `title`, `abstract`, `text`, `year`, `source`, ...) |
| `primekg_to_cui.csv` | PrimeKG node → UMLS CUI (`node_index, node_id, node_type, node_name, cui, match_method`) |
| `medcpt_test/` | MedCPT Article embeddings for the first 64 docs (`embed_corpus.py --limit 64`), a smoke-test fixture |

## On Drive only (too large for git)

| file | size |
| --- | --- |
| `corpus.jsonl` | 422 MB (100,543 docs) |
| `corpus.parquet` | 159 MB |
| `primekg_edges_cui.tsv` | 205 MB |
| `bm25/` (bm25s index + `pmids.json`) | ~126 MB |
| `medcpt/embeddings.npy` (+ `chunk_*.npy`, `pmids.json`) | 295 MB (+ 310 MB chunks) |
| `dense_parts/` | output of `build_dense.py` |

Scripts that build these are in `scripts/`; the Colab notebooks are in `notebooks/`.
