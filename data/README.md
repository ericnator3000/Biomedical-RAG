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
| `medcpt/embeddings.npy` (+ `pmids.json`) | 295 MB, abstract-only embeddings (input to `build_dense --reuse`) |

The files the code actually loads (`corpus.parquet`, `concepts.parquet`, `relations.json`, `seed_kg.parquet`,
`bm25/`, `dense.npy`, `dense_ids.json`) are built by the modules in `biorag/data/` and fetched with
`python -m biorag.data.fetch_data`; see `biorag/data/README.md`. The Colab notebooks are in `notebooks/`.
