#!/bin/bash
# Post-cutoff experiment (step 3), end to end. Every stage is resumable/cached; rerunning skips finished work.
# Needs OPENAI_API_KEY (and BIORAG_LLM_MAX_USD) in .env. ~$45 with ~70k recent papers (the offline KG is ~$0.0005
# per paper). Run from the repo root:
#     bash scripts/run_recent.sh [stage]   stages: fetch corpus bench kg runs reps terra compare (default: all)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python}
[ -x "$PY" ] || PY=python
STAGE=${1:-all}
RAW=data_local/raw/recent.jsonl
export BIORAG_SHARED=data_local     # one LLM cache and spend total for both data directories
run() { [ "$STAGE" = all ] || [ "$STAGE" = "$1" ]; }

if run fetch; then   # PubMed abstracts that entered PubMed on/after 2026-06-01 (no API key needed)
  $PY -m biorag.data.fetch_corpus --queries scripts/queries_recent.tsv --out $RAW --min-edat 2026/06/01
fi
if run corpus; then  # data_recent/: base corpus + recent papers, BM25, dense vectors for the new rows only
  $PY -m biorag.data.add_recent --jsonl $RAW --base data_local --out data_recent
  $PY -m biorag.data.build_dense --corpus data_recent/corpus.parquet --out data_recent --base data_local
fi
export BIORAG_DATA=data_recent
if run bench; then   # bench_recent/ and bench_recent_twice/: every candidate that passes the fact check
  $PY -m biorag.eval.build_benchmark_recent --out bench_recent --max-checks 3000 --n 1000 --hop1-retries 2
fi
if run kg; then      # offline KG: seed KG + triples extracted from every recent paper
  # (a cheaper subset build: --bench bench_recent --pool data_recent/recent_docs.json --k 10 --random 4000)
  $PY -m biorag.data.build_full_kg --docs data_recent/recent_docs.json --out-name full_kg_recent.parquet --workers ${KG_WORKERS:-32}
fi
CONFIGS="recent_baseline_none recent_baseline_bm25 recent_baseline_fusion recent_kg_pop_none recent_kg_offline \
         recent_kg_learn recent_kg_learn_twice"
runs_in() {  # runs_in DIR CONFIG...: run each config into DIR unless it already has metrics.json
  local dir=$1; shift
  for c in "$@"; do
    if [ -f $dir/$c/metrics.json ]; then echo "skip $dir/$c"; continue; fi
    echo "=== $dir/$c $(date +%T)"
    BIORAG_RUNS=$dir $PY -m biorag.pipeline.run configs/$c.yaml
  done
}
if run runs; then
  runs_in runs/recent $CONFIGS
fi
if run reps; then    # two more repeats of every config with fresh answer samples (answers not read from cache)
  for r in 2 3; do BIORAG_LLM_SALT=rep$r runs_in runs/recent_rep$r $CONFIGS; done
fi
if run terra; then   # second answer model (GPT-6.1 Terra answers, GPT-6 Luna judges) on the key arms
  runs_in runs/recent recent_terra_baseline_none recent_terra_baseline_fusion recent_terra_kg_pop_none \
    recent_terra_kg_offline
fi
if run compare; then  # primary claim: each KG arm vs the no-KG fusion baseline (McNemar + bootstrap CI)
  for b in recent_kg_offline recent_kg_learn; do
    $PY -m biorag.eval.compare recent_baseline_fusion $b --runs runs/recent
  done
  $PY -m biorag.eval.compare recent_baseline_fusion recent_kg_learn_twice --runs runs/recent --b-suffix _r2
  $PY -m biorag.eval.compare recent_kg_pop_none recent_kg_offline --runs runs/recent
  $PY -m biorag.eval.compare recent_baseline_none recent_baseline_fusion --runs runs/recent
  $PY -m biorag.eval.compare recent_kg_pop_none recent_kg_learn --runs runs/recent
  REPS="--reps runs/recent_rep2 runs/recent_rep3"
  if [ -f runs/recent_rep3/recent_kg_learn_twice/metrics.json ]; then   # the same comparisons pooled over 3 repeats
    for b in recent_kg_offline recent_kg_learn; do
      $PY -m biorag.eval.compare recent_baseline_fusion $b --runs runs/recent $REPS
    done
    $PY -m biorag.eval.compare recent_baseline_fusion recent_kg_learn_twice --runs runs/recent --b-suffix _r2 $REPS
    $PY -m biorag.eval.compare recent_kg_pop_none recent_kg_offline --runs runs/recent $REPS
    $PY -m biorag.eval.compare recent_kg_pop_none recent_kg_learn --runs runs/recent $REPS
    $PY -m biorag.eval.compare recent_baseline_none recent_baseline_fusion --runs runs/recent $REPS
  fi
  if [ -f runs/recent/recent_terra_kg_offline/metrics.json ]; then
    $PY -m biorag.eval.compare recent_terra_baseline_fusion recent_terra_kg_offline --runs runs/recent
    $PY -m biorag.eval.compare recent_terra_kg_pop_none recent_terra_kg_offline --runs runs/recent
    $PY -m biorag.eval.compare recent_terra_baseline_none recent_terra_baseline_fusion --runs runs/recent
  fi
fi
