#!/bin/bash
# Post-cutoff experiment (step 3), end to end. Every stage is resumable/cached; rerunning skips finished work.
# Needs OPENAI_API_KEY (and BIORAG_LLM_MAX_USD) in .env. Estimated cost $7-10. Run from the repo root:
#     bash scripts/run_recent.sh [stage]      stages: fetch corpus kg bench runs compare (default: all)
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
if run kg; then      # offline KG: seed KG + triples from recent papers (gold + search hits + 4000 random)
  $PY -m biorag.data.build_full_kg --bench bench_recent --pool data_recent/recent_docs.json --k 10 --random 4000 \
    --out-name full_kg_recent.parquet
fi
if run bench; then   # bench_recent/ and bench_recent_twice/
  $PY -m biorag.eval.build_benchmark_recent --out bench_recent
fi
if run runs; then
  export BIORAG_RUNS=runs/recent
  for c in recent_baseline_none recent_baseline_bm25 recent_baseline_fusion recent_kg_pop_none \
           recent_kg_offline recent_kg_learn recent_kg_learn_twice; do
    if [ -f runs/recent/$c/metrics.json ]; then echo "skip $c"; continue; fi
    echo "=== $c $(date +%T)"
    $PY -m biorag.pipeline.run configs/$c.yaml
  done
fi
if run compare; then  # primary claim: each KG arm vs the no-KG fusion baseline (McNemar + bootstrap CI)
  for b in recent_kg_offline recent_kg_learn; do
    $PY -m biorag.eval.compare recent_baseline_fusion $b --runs runs/recent
  done
  $PY -m biorag.eval.compare recent_baseline_fusion recent_kg_learn_twice --runs runs/recent --b-suffix _r2
  $PY -m biorag.eval.compare recent_kg_pop_none recent_kg_offline --runs runs/recent
  $PY -m biorag.eval.compare recent_baseline_none recent_baseline_fusion --runs runs/recent
fi
