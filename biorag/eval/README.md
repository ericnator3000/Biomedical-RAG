# Benchmark and evaluation (Person 4)

The questions every run answers, and the code that scores every run. Scoring reads only `RunRecord` fields
(plus the run's own `config.yaml`), so it works on any run whatever produced it.

## Status

| Piece | State |
| --- | --- |
| `records.py` (RunRecord JSONL), `benchmark.py`, `judge.py`, `metrics.py`, `tables.py` | built, tested on fixtures |
| `baselines.py` (`run_no_retrieval`, `run_bm25`) | not yet: needs `biorag.pipeline` `answer()` (Person 5) and `build_context` (Person 2) |
| the ~150 benchmark questions, `streams.json`, `splits.json` | not yet: need Person 1's corpus and `seed_kg.parquet` |
| PubMedQA anchor set (`bench/anchor/`) | not yet: needs its PMIDs added to the corpus |
| judge against the real `complete()` | untested: `biorag/common/llm.py` does not exist yet |

## Needs from others

If any of these will differ from what is written here, tell Person 4 before building on it.

- **Person 5:**
  - `biorag/common/llm.py` with `complete(...)` per the spec; `json=True` must return a JSON string.
  - Where `answer(query, context, qid, cfg)` lives (the baselines must call the same function as the KG runs).
  - A harness that follows the next section (stream order, `records.py`, `config.yaml` written before `evaluate`).
  - Real model names in `configs/default.yaml`. Proposed: answer and extract = Haiku 5.5, judge and draft = Sonnet 5.5.
- **Person 1:**
  - `biorag.data.corpus` (`get`, `ids`, `sample`), `bm25_search`, `seed_kg.parquet`, `concepts.parquet`, `relations.json`.
  - Until then, the three files from the shared Drive: `corpus.jsonl`, `primekg_to_cui.csv`, `primekg_edges_cui.tsv`.
  - The final corpus format and ID scheme (`corpus.parquet`, `PMID:...`, `PMC...#pN`).
  - The PubMedQA anchor PMIDs added to the corpus (Person 4 will send the list).
- **Person 2:** merge `forward-path` (the BM25 baseline reuses `build_context`), and later read `bench/splits.json`
  in `eval_linking` instead of the first 30 questions.
- **Person 3:** `results/layer_stats.csv` as the spec describes. Suggestion for `coverage`: count only edges with
  `doc_ids`. PrimeKG already has edges for almost every concept, so counting seed edges makes every query a hit and
  the reverse path never fires.

## For Person 5 (harness)

```python
from biorag.common.records import write_records, read_records
from biorag.eval.benchmark import load_benchmark
from biorag.eval.metrics import evaluate

questions = load_benchmark(cfg.bench.stream, cfg.bench.dir)   # sorted by stream_idx for that stream
write_records(f"runs/{cfg.exp_id}/records.jsonl", records)    # one RunRecord per question, stream order
# write runs/<exp_id>/config.yaml BEFORE calling evaluate: it reads bench.dir and llm.judge_model from it
evaluate(cfg.exp_id)   # {"recall@5", "recall@10", "ndcg@10", "all_hops_recall@10", "answer_acc"}
```

- `Hit`s in a record are the ranking, best first. `evaluate` ranks by list position and ignores `Hit.score`,
  because fused and dense-backfilled hits carry scores on different scales.
- `kg_size` and `cost` need only the keys the spec defines. Missing KG sizes count as 0 (the baselines have no KG).
- `evaluate` calls the judge (`complete(role="judge", model=cfg.llm.judge_model, json=True)`) once per question;
  `complete` caches on disk, so re-scoring a run is cheap.

## For Person 2 (`eval_linking`)

`bench/questions.jsonl` is one `Question` (see `biorag/common/schema.py`) per JSON line. `hop_chain` alternates
concept IDs (even positions, `UMLS:C...`) and relations (odd positions, names from `relations.json`).
A `_rev` suffix on a relation means the edge is walked backwards, e.g.
`["UMLS:C0011860", "indication_rev", "UMLS:C0025598", "drug_effect", "UMLS:C0001128"]`.
`bench/splits.json` will list ~30 stratified dev qids for threshold tuning; the first 30 by `stream_idx` are
all one or two diseases once the stream is clustered, so use the split instead.

## Files

```
bench/questions.jsonl   Question per line; stream_idx is the clustered order, frozen at Milestone 1
bench/streams.json      {"shuffled": [qid, ...]}: every non-default order, listing each qid once
bench/anchor/           the same layout for the PubMedQA anchor set; select it with bench.dir
runs/<exp_id>/          records.jsonl and config.yaml, written by the harness (gitignored)
results/summary.csv     exp_id, metric, value (each metric's mean and its 95% bootstrap CI bounds)
results/over_time.csv   exp_id, stream_idx, answer_acc_cum, recall10_cum, cost_tokens_cum, gpu_s_cum,
                        kg_trusted, kg_learned
```

Qrels are not stored: `build_qrels(questions)` derives `{qid: {article_id: 1}}` from `gold_doc_ids`, so there is no
second copy to go stale.

## Metrics

Hits are collapsed to articles (`doc_id.split("#")[0]`, first occurrence kept) before scoring, so a paper retrieved
as three chunks takes one slot and chunk or abstract IDs score the same.

- `recall@5`, `recall@10`, `ndcg@10`: ranx, binary relevance.
- `all_hops_recall@10`: 1 if every gold article is in the top 10 articles, else 0.
- `answer_acc`: LLM judge returns 1 if the answer commits to `answer` or one of `aliases`.

A question with no hits scores 0 on every retrieval metric (the no-retrieval baseline).

## Config

`bench: {dir: bench, stream: clustered}` in `configs/default.yaml`. `stream` is `clustered` (the order in
`questions.jsonl`) or any name in `streams.json` (`shuffled`). The anchor set is `bench: {dir: bench/anchor}`.

## Commands

```bash
python -m biorag.eval.tables exp_a exp_b      # writes results/summary.csv and results/over_time.csv
pytest tests/eval                             # ~15 s: ranx compiles with numba on first use
```

`validate(questions, corpus_ids, relations)` in `benchmark.py` raises `ValueError` listing every problem
(duplicate qids, gold articles missing from the corpus, malformed `hop_chain`). Run it before freezing
`questions.jsonl`.
