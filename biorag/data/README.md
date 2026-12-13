# Data and indexing (Person 1)

Everything here reads and writes `$BIORAG_DATA` (default `data_local/`, gitignored).

## Files

| file | built by | contents |
| --- | --- | --- |
| `corpus.parquet` | `fetch_corpus.py` + chunking (on Drive) | 271,891 `Doc` rows: 91,364 `PMID:<n>` abstracts, 180,527 `PMC<n>#p<i>` ~200-word windows of 9,179 PMC articles |
| `relations.json` | `build_primekg` | the 30 PrimeKG relation names |
| `concepts.parquet` | `build_primekg` | 126,409 concepts (`concept_id, preferred_name, synonyms, semantic_type`); 89% `UMLS:<CUI>`, the rest `PKG:<node_index>` |
| `seed_kg.parquet` | `build_primekg` | 4,032,162 trusted PrimeKG triples, one direction per edge |
| `bm25/` | `build_bm25` | bm25s index over title + text, plus `doc_ids.json` |
| `dense.npy`, `dense_ids.json` | `build_dense` | MedCPT Article embeddings (271,891 x 768), row order = `dense_ids.json` |
| `full_kg.parquet` | `build_full_kg` | seed + LLM triples from ~13k docs (the offline ceiling run) |

`data_recent/` (post-cutoff experiment, `scripts/run_recent.sh`) is a second data directory: `add_recent` writes the
base corpus plus PubMed abstracts that entered PubMed on or after 2026-06-01 (fetched with
`fetch_corpus --min-edat`, reviews and guidelines skipped), `recent_docs.json` (`{doc_id: Entrez date}`) and
`bm25/`, and hard-links the static files; `build_dense --base data_local` embeds only the new rows, and
`build_full_kg --docs data_recent/recent_docs.json --out-name full_kg_recent.parquet` builds its offline KG; add later papers with `build_full_kg --docs <ids> --base full_kg_recent.parquet`, which
extracts only the docs not already in `full_kg_recent_docs.json` (same KG as a full rebuild). Run
against it with `BIORAG_DATA=data_recent BIORAG_SHARED=data_local` so the LLM cache and spend total are shared.

## API

```python
from biorag.data import corpus, retrieval
corpus.get("PMID:28417525")        # Doc | None
corpus.ids(); corpus.sample(100, seed=0)
retrieval.bm25_search("metformin lactic acidosis", 10)   # list[Hit], source="bm25"
retrieval.dense_search("metformin lactic acidosis", 10)  # list[Hit], source="dense" (MedCPT, GPU if present)
retrieval.encode_query(text); retrieval.doc_embeddings(doc_ids)
```

## Rebuilding from scratch

```bash
# raw inputs in data_local/raw/: kg.csv (PrimeKG, Harvard Dataverse file 6180620),
# medcpt/embeddings.npy + pmids.json (abstract embeddings, team Drive); corpus.parquet in data_local/
python -m biorag.data.build_primekg                 # relations, concepts, seed KG (~30 s)
python -m biorag.data.build_bm25                    # ~2 min
python -m biorag.data.build_dense --reuse data_local/raw/medcpt --batch-size 32   # ~20 min on a 4 GB GPU
python -m biorag.data.build_fixtures                # tests/fixtures (needs the files above)
python -m biorag.data.build_full_kg                 # after bench/ exists and PROMPT_VERSION is frozen
python -m biorag.data.figures                       # after python -m biorag.eval.tables ...
```

Or skip all of that and download the built files: `python -m biorag.data.fetch_data --folder <Drive folder>`.

## Notes

- PrimeKG lists every edge both ways; `build_primekg` keeps the direction whose head type comes first
  in `drug, exposure, disease, effect/phenotype, anatomy, pathway, biological_process, ...,
  gene/protein` (so `indication` is drug -> disease), and (smaller, larger) ID for same-type relations.
- No UMLS MRCONSO is used, so synonyms are only the extra PrimeKG names of a merged CUI.
- The test fixture (`tests/fixtures/`) is a complete small `$BIORAG_DATA`: 20 abstracts, 50 seed
  triples, their concepts, a BM25 index, real MedCPT vectors and a 3-question `bench/`.
