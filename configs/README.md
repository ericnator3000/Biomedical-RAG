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
| `verifier_flag_all` | `verifier: flag_all` | naive verifier baseline |
| `verifier_cooccur` | `verifier: cooccur` | co-occurrence verifier baseline |

Before running `pop_random`, set `kg.random_docs` to the number of docs the `default` run ingested.
Set `llm.*_model` in `default.yaml` once the team picks models; `judge_model` must differ from
`answer_model`.
