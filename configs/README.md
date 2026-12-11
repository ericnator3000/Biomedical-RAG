# Experiment configs

Each file is merged over `default.yaml`; `exp_id` must equal the file name.

```bash
python -m biorag.pipeline.run configs/<exp_id>.yaml            # writes runs/<exp_id>/
python -m biorag.pipeline.run configs/<exp_id>.yaml --limit 5   # smoke run
BIORAG_LLM_MODEL=mock python -m biorag.pipeline.run ...         # offline, no API calls
```

Every run uses `default.yaml` except for the one setting it changes.

| exp_id | changes | question |
| --- | --- | --- |
| `default` | none: ppr, layers trusted + learned, query population, LLM verifier | main system |
| `baseline_none` | `retrieval.mode: none` | no retrieval (Person 4's baseline) |
| `baseline_bm25` | `retrieval.mode: bm25` | plain BM25 RAG (Person 4's baseline) |
| `fwd_naive`, `fwd_append`, `fwd_rrf`, `fwd_ppr` | `forward.strategy` | which expansion strategy (Person 2) |
| `layers_trusted` | `forward.layers: [trusted]` | does the learned layer help? |
| `pop_none` | `kg.population: none` | seed KG only, never grows |
| `pop_offline` | `kg.population: offline` | ceiling: KG built from the whole corpus up front |
| `pop_random` | `kg.population: random` | same budget, random docs instead of query-driven |
| `heldout`, `heldout_pop_none` | `kg.seed_path`: seed KG without the benchmark's own facts (and `population: none`) | does learning help when the answer is not already in the graph? |
| `heldout_twice` | `heldout` on `bench_v2_twice`: 25 questions, then the same 25 again (`_r2`) | does what was learned help the second time? |
| `v3_*` | the same runs on `bench_v3` (80 questions; held-out KG `seed_kg_heldout_v3.parquet` from `build_heldout_kg --bench bench_v3 --out seed_kg_heldout_v3.parquet`) | bigger benchmark |
| `v3_baseline_fusion` | `retrieval.mode: fusion` (BM25 + dense RRF, no KG) | control: does the graph add anything beyond the search that `fuse_query` mixes in? |
| `v3_default_nofuse`, `v3_heldout_nofuse`, `v3_fwd_{naive,append,rrf,ppr}_nofuse` | `forward.fuse_query: false` | graph retrieval on its own; the strategy comparison without the shared fused search |
| `v3_heldout_evall`, `v3_heldout_evoff` | `forward.evidence_first: all` / `off` (default `promoted`) | does ranking single-paper learned facts first explain "learning hurts"? `evall` reproduces the samik-5 runs |
| `v3_heldout_marked` | `forward.mark_learned: true` | does labelling unverified learned facts in the context help? |

| `recent_*` | `bench.dir: bench_recent`, run with `BIORAG_DATA=data_recent` (`scripts/run_recent.sh`) | post-cutoff: does KG-RAG beat RAG without a KG on findings the model cannot know? Primary: `recent_kg_offline` (seed + KG from every recent paper, `kg.offline_path`) and `recent_kg_learn` vs `recent_baseline_fusion`; supporting: `recent_baseline_none` (novelty check), `recent_baseline_bm25`, `recent_kg_pop_none`, `recent_kg_learn_twice` |

Compare any two finished runs with `python -m biorag.eval.compare A B` (McNemar p for answers, paired bootstrap
CIs for answers and recall); add `--b-suffix _r2` to use the second pass of a `*_twice` run.
| `verifier_flag_all` | `verifier: flag_all` | naive verifier baseline |
| `verifier_cooccur` | `verifier: cooccur` | co-occurrence verifier baseline |

Before running `pop_random`, set `kg.random_docs` to the number of docs the `default` run ingested.
Set `llm.*_model` in `default.yaml` once the team picks models; `judge_model` must differ from
`answer_model`. The provider comes from the model name, and roles can mix providers:

```yaml
# example only: extraction is the high-volume role (~100k abstracts for the full KG)
llm: {answer_model: gpt-6.1-terra, extract_model: gpt-6-luna, judge_model: gemini-4-hydrogen, draft_model: gpt-6.2-sol}
```

| model name | provider | install | key |
| --- | --- | --- | --- |
| `gpt-...` or `openai:<model>` | OpenAI (Responses API) | `pip install openai` | `OPENAI_API_KEY` |
| `gemini-...` or `gemini:<model>` | Google Gemini | `pip install google-genai` | `GEMINI_API_KEY` |
| `mock` | offline, no API | — | — |

Current models (price per 1M input / output tokens):

| OpenAI | | Gemini | |
| --- | --- | --- | --- |
| `gpt-6.2-astra` (most capable) | $8 / $40 | `gemini-4-carbon` (most capable) | $4 / $20 |
| `gpt-6.2-sol` (general purpose) | $2 / $10 | `gemini-4-neon` | $3 / $15 |
| `gpt-6.1-terra` (fast) | $1 / $5 | `gemini-4-argon` | $4 / $20 |
| `gpt-6-luna` (cheapest, high volume) | $0.10 / $0.50 | `gemini-4-hydrogen` (fast) | $1.50 / $7.50 |
| | | `gemini-3.8-flash` | $0.75 / $3.75 until 2026-12-31, then $1.50 / $7.50 |
| | | `gemini-3.5-flash-lite` (cheapest) | $0.30 / $2.50 |

Use `openai:<model>` for OpenAI models not named `gpt-...`, or with `OPENAI_BASE_URL` for an
OpenAI-compatible server that implements the Responses API.
