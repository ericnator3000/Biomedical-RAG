# Benchmark and evaluation (Person 4)

The questions every run answers, and the code that scores every run. Scoring reads only `RunRecord` fields
(plus the run's own `config.yaml`), so it works on any run whatever produced it.

## Status

| Piece | State |
| --- | --- |
| `records.py` (RunRecord JSONL), `benchmark.py`, `judge.py`, `metrics.py`, `tables.py` | built, tested |
| `baselines.py` (`run_no_retrieval`, `run_bm25`, `run_fusion`) | built; same `answer()` and `build_context` as the KG runs; tested on the fixture |
| `compare.py` (paired McNemar + bootstrap CIs between two runs) | built, tested |
| `build_benchmark.py` (questions, `streams.json`, `splits.json`) | built; dry run gives 145 questions over 25 topics |
| PubMedQA anchor set (`bench/anchor/`) | not built (optional; not in the spec) |

Changes made while integrating:
- `evaluate` / `score_run` default to `$BIORAG_RUNS` (the directory the harness writes), not a fixed `runs/`.
- A run in which no question has hits (the no-retrieval baseline) scores 0 on every retrieval metric instead of
  crashing ranx.
- The judge resolves its model through `llm.model_for("judge", cfg)`, so `BIORAG_LLM_MODEL=mock` reaches it, and
  a malformed judge reply counts as incorrect.
- The harness loads questions with `load_benchmark(cfg.bench.stream, cfg.bench.dir)`.

## Comparing two runs

```bash
python -m biorag.eval.compare v3_heldout_pop_none v3_heldout      # learning off vs on
python -m biorag.eval.compare v3_heldout v3_heldout_twice --b-suffix _r2   # first vs second pass
```

Prints correct counts, questions fixed and broken, the exact McNemar p over those, and paired bootstrap 95% CIs
for the accuracy and recall differences; writes `results/compare_<A>_vs_<B>.json`. With 80 questions a gap of
2-4 answers is within noise (4 fixed / 7 broken: p = 0.55), so report the CI, not just the two accuracies.

`retrieval.mode: fusion` (`run_fusion`) is BM25 + dense RRF with no KG, the same search `forward.fuse_query`
mixes into the graph runs; compare KG runs against it, not only against plain BM25.

## Building the benchmark

```bash
python -m biorag.eval.build_benchmark            # the draft model writes the wording; --draft template for no LLM
```

Every question is a 2-hop chain through the seed KG whose answer is the middle (bridge) entity:

| template | chain | question shape |
| --- | --- | --- |
| t1 | D1 -indication_rev-> **X** -contraindication-> D2 | drug for D1 but contraindicated in D2 |
| t2 | D -indication_rev-> **X** -drug_effect-> E | drug for D that causes E |
| t3 | D -off-label use_rev-> **X** -indication-> D2 | drug indicated for D2, used off-label for D |
| t4 | X -indication-> **D** -disease_phenotype_positive-> P | disease treated by X presenting with P |

A chain is kept only if its answer is unique in the seed KG and each hop has a corpus document naming both of its
entities (found with BM25, then a name match); those two documents are the gold evidence, so `all_hops_recall@10`
asks for both. Topics are the 25 diseases with the most indications and corpus coverage; `questions.jsonl` is in
topic order (the clustered stream), `streams.json` holds a seeded shuffle, and `splits.json` a 30-question dev
split stratified by template. Aliases come from the concept's PrimeKG synonyms plus the drafting model.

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
`eval_linking` reads `bench/splits.json["dev"]` (done). Because the answer is the unnamed middle concept,
it tunes the threshold on recall of the two named endpoints.

### Post-cutoff benchmark (`bench_recent/`)

`build_benchmark_recent` (run by `scripts/run_recent.sh`) makes questions whose second hop is a finding first
published after the answer model's pre-training cutoff (2026-05-18), so a closed-book model cannot know it:

| template | chain | question shape |
| --- | --- | --- |
| t1 | D -indication_rev-> **X** -contraindication-> C | drug for D that should be avoided in C |
| t2 | D -indication_rev-> **X** -drug_effect-> C | drug for D associated with C |
| t5 | D -indication_rev-> **X** -indication-> C | drug for D that has shown benefit in C |

Hop 1 is a seed-KG fact with a supporting corpus document; hop 2 is a finding the extract model read from a recent
paper, normalised with the linker, whose concept pair has no edge in the seed KG. The judge confirms each fact
against its document and that hop 2 is new evidence. Unlike v2, questions are not filtered by whether any
retriever finds their documents, nor by closed-book correctness. `meta.json` records each question's recent
paper and Entrez date; `bench_recent_twice/` repeats every question (`_r2`) for the second-pass run.

**Results (final, 2026-12-13).**

- **Setup:** 101 questions; GPT-6 Luna answers, GPT-6.1 Terra judges. Comparisons are in `results/compare_recent_*.json`; files ending `_reps.json` are pooled over the 3 repeats.
- **Source:** 56,348 recent papers (Entrez date 2026-06-01 to 2026-12-11) gave 661 candidate chains, of which 101 passed the fact check (t2 65, t5 36).
- **Offline KG:** `recent_kg_offline` uses an offline KG extracted from every recent paper. That added 104,537 triples to the seed KG, at about $0.0005 per paper.
- **Repeats:** every config ran 3 times. `BIORAG_LLM_SALT=rep2` and `rep3` draw new answers instead of reading them from the cache. Retrieval is deterministic, so the recall columns are identical across repeats.

| run | answer acc, repeats 1 / 2 / 3 | mean | recall@10 | all-hops R@10 |
| --- | --- | --- | --- | --- |
| `recent_baseline_none` (closed book) | 0.376 / 0.297 / 0.297 | 0.323 | – | – |
| `recent_baseline_bm25` | 0.446 / 0.436 / 0.446 | 0.442 | 0.178 | 0.030 |
| `recent_baseline_fusion` (BM25 + dense, no KG) | 0.515 / 0.535 / 0.515 | 0.521 | 0.267 | 0.040 |
| `recent_kg_pop_none` (seed KG only) | 0.465 / 0.505 / 0.505 | 0.492 | 0.267 | 0.040 |
| `recent_kg_learn` (seed KG + query-time learning) | 0.436 / 0.446 / 0.436 | 0.439 | 0.262 | 0.030 |
| `recent_kg_learn_twice`, second pass (`_r2`) | 0.455 / 0.436 / 0.426 | 0.439 | 0.272 | 0.040 |
| **`recent_kg_offline`** (seed KG + every recent paper) | **0.634 / 0.634 / 0.673** | **0.647** | **0.322** | **0.099** |

Paired tests. For a single run: exact McNemar. Pooled over the 3 repeats: an exact sign test over questions whose mean accuracy differs, with a bootstrap 95% CI of the mean accuracy difference.

| comparison | single run (repeat 1) | pooled over 3 repeats |
| --- | --- | --- |
| **fusion → offline KG (primary)** | 52 → 64, 19 fixed / 7 broken, p = 0.029 | **+12.5 pts [+3.6, +21.8], 24 vs 9 questions, p = 0.014** |
| seed KG → offline KG (value of the new facts) | 47 → 64, 24 / 7, p = 0.003 | +15.5 pts [+5.9, +25.4], 27 vs 10, p = 0.008 |
| fusion → query-time learning | 52 → 44, 2 / 10, p = 0.039 | −8.3 pts [−13.5, −3.3], 4 vs 17, p = 0.007 |
| fusion → learning, second pass | 52 → 46, 2 / 8, p = 0.11 | −8.3 pts [−14.2, −3.0], 5 vs 15, p = 0.041 |
| seed KG → query-time learning | 47 → 44, 2 / 5, p = 0.45 | −5.3 pts [−9.6, −1.3], 4 vs 11, p = 0.12 |
| closed book → fusion | 38 → 52, 25 / 11, p = 0.029 | +19.8 pts [+10.2, +29.4], 31 vs 9, p = 0.0007 |

**Second answer model.** Config: `recent_terra_*`, one run each. GPT-6.1 Terra answers and GPT-6 Luna judges, because the judge must differ from the answer model.

| comparison | Terra accuracy | test |
| --- | --- | --- |
| closed book → fusion | 0.337 → 0.574 | p < 0.001 |
| seed KG → offline KG | 0.505 → 0.673 | p = 0.002 |
| fusion → offline KG | 0.574 → 0.673, +9.9 pts [0.0, +19.8] | 19 fixed / 9 broken, p = 0.087 |

So the stronger model shows the same direction, but its gain over fusion is not significant on a single run.

**Speed and cost.**

*Measurement:*
- Questions ran one at a time on one machine.
- Seconds per question come from the per-question log lines and stage timestamps in `data_recent/step3c.log`. They are averaged over repeats 2 and 3, where every answer was a fresh API call.
- The answer call is not timed on its own, and the baseline times include loading the search indexes. Read them as about ±1 s.
- Tokens per question come from `runs/recent/*/cost.json`. They are priced at Luna $0.10 / $0.50 and Terra $1 / $5 per million input / output tokens.

| run | s / question | search only (no LLM) | answer output tokens | $ / question |
| --- | --- | --- | --- | --- |
| `recent_baseline_none` | ~9.3 | – | 1,203 | 0.00061 |
| `recent_baseline_bm25` | ~5.7 | ~0.01 s | 696 | 0.00062 |
| `recent_baseline_fusion` | ~5.0 | ~0.1 s | 552 | 0.00057 |
| `recent_kg_pop_none` | ~6.4 | ~0.6 s | 554 | 0.0038 (0.00061 without claim checking) |
| **`recent_kg_offline`** | **~4.8** | ~0.6 s | 336 | **0.0017 (0.00054 without claim checking)** |
| `recent_kg_learn` | ~21 live (~7 with paper reading cached) | ~0.5 s | 569 | 0.0068 (0.0044 without claim checking) |

Claim checking (`verifier: llm`) is one Luna call that splits the answer into claims, plus Terra calls that label any claim not already an edge in the KG. It labels the answer after it is written, so a deployed system can skip it. Without it, the KG runs make no LLM call besides the answer: linking (scispaCy + SapBERT), path ranking and PPR all run locally.

*Findings:*
- **Search time:** graph search costs about 0.5 s more than fusion. But offline-KG answers are shorter, so a question takes about as long overall.
- **Graph load:** loading the 4.1M-triple KG takes about 3.5 min per process. A server would pay this once.
- **Query-time learning** reads about 10 papers with the extract model per question. That makes it about 4× slower and about 10× costlier than fusion.

*One-time cost of the offline KG:*
- **Money:** extracting all 56,348 recent papers with Luna cost about $24.70, about $0.00044 per paper (from the spend counter before and after the build).
- **Time:** about 2.8 h in one go. The serialized linking step caps throughput at about 5.6 papers/s, whatever the worker count. Our build took about 3.9 h because of a spend-limit stop and a restart.
- **Updates:** `build_full_kg --base full_kg_recent.parquet --docs <ids>` loads the saved KG and extracts only papers not already in it, giving the same KG as a full rebuild. Each new paper is read once, about $0.44 per 1,000 papers, plus about 1–2 min to load and save the KG (55 s load measured on the 4.1M-triple KG). A full rebuild is needed only when the extractor prompt, relation list, extract model, linker index or seed KG changes. All of PubMed (about 4k papers a day) would cost roughly $1.80 a day; this is an extrapolation, not a measurement.

*Spreading the build over questions:*
- **101 questions:** about $0.24 per question, or about $2 per extra correct answer over fusion.
- **10,000 questions:** about $0.0025 per question.
- **Against query-time learning:** the offline KG is cheaper in total after roughly 5,000–6,500 questions, and it is more accurate and faster at every volume.
- **Corpus size:** build cost grows with the number of papers, not the number of questions.

**Earlier 64-question version (2026-12-12).**
- Built from 36,493 recent papers. The offline KG came from a 4,326-paper subset: gold papers, search hits, and 4,000 random papers.
- Result: fusion 25/64 → offline KG 38/64, p = 0.004.
- The runs are kept in `runs/recent_v64`. The questions are superseded by the 101-question benchmark, whose larger paper set also produced different chains.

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
