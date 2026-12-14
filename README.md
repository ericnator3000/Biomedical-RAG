# Self-Evolving Knowledge Graphs for Biomedical RAG (CMSC723)

A RAG system over PubMed/PMC that starts from a trusted PrimeKG seed graph and learns new triples from the
documents it retrieves while answering a stream of multi-hop questions.

**Start here:** [docs/OVERVIEW.md](docs/OVERVIEW.md) is a 5-minute summary of what we built, the results and the
contribution.

| package | what |
| --- | --- |
| `biorag/data` | corpus, BM25 + MedCPT retrieval, PrimeKG seed KG, test fixture, full-KG build, figures |
| `biorag/forward` | entity linking (scispaCy + SapBERT), 2-hop paths, expansion (naive / append / rrf / ppr) |
| `biorag/kg` | `KGStore`, LLM triple extraction, coverage cache, promotion |
| `biorag/eval` | benchmark builder, LLM judge, metrics, baselines, tables |
| `biorag/pipeline` | the harness (`run.py`), answer generation, verifier |
| `biorag/common` | schema, config, LLM client, cost log, paths |

## Setup

```bash
python -m venv .venv && .venv/Scripts/pip install -e ".[all]"   # torch with CUDA: install it first
python -m spacy download en_core_sci_md  # or the scispaCy wheel URL
export OPENAI_API_KEY=...                # GPT-6 Luna; GPT-6.1 Terra as judge (PowerShell: $env:OPENAI_API_KEY="...")
python -m biorag.data.fetch_data --folder <team Drive folder>   # into data_local/
```

`$BIORAG_DATA` (default `data_local/`) holds the data; `$BIORAG_RUNS` (default `runs/`) the run outputs.
Set `BIORAG_LLM_MODEL=mock` to run anything without API calls.

## Runbook

```bash
python -m biorag.forward.build_linker_index           # SapBERT index over concepts.parquet (GPU, once)
python -m biorag.eval.build_benchmark                 # bench/ (in git), ~150 questions; the draft model writes the wording
python -m biorag.forward.eval_linking                 # tune forward.link_threshold on the dev split
python -m biorag.data.build_full_kg                   # offline ceiling KG (pop_offline)
for c in configs/{baseline_none,baseline_bm25,fwd_naive,fwd_append,fwd_rrf,fwd_ppr,pop_none,pop_random,pop_offline,verifier_cooccur,verifier_flag_all,layers_trusted}.yaml; do
  python -m biorag.pipeline.run $c                    # --limit 5 for a smoke run
done
bash scripts/run_recent.sh                            # post-cutoff experiment: fetch, data_recent/, KG, bench_recent/, runs, compare
python -m biorag.eval.tables                          # results/*.csv
python -m biorag.data.figures                         # figures/*.pdf
```

## Tests

```bash
pytest -m "not models"   # fast, no models or data (~15 s)
pytest -m models         # real SapBERT / MedCPT / scispaCy on tests/fixtures
```
