# Project overview (5-minute read)

**Self-Evolving Knowledge Graphs for Biomedical RAG** (CMSC723). A retrieval-augmented QA system over PubMed that
adds a UMLS-keyed knowledge graph (KG) to plain search, and a test of two ways to keep that KG current.

## Contribution

Building a KG from the literature offline and using it for RAG is not new (e.g. SemMedDB, GraphRAG,
biomedical KG-RAG systems; LightRAG already updates incrementally). Our contribution is **evidence about when KG
population helps**, from a controlled experiment:

1. **An offline-updated KG beats the best RAG without a KG on new research.** On two-hop questions whose second
   fact was published after the model's training cutoff, accuracy rises from 52.1% to 64.7%
   (+12.5 points, 95% CI [+3.6, +21.8], p = 0.014, 3 repeats). The baseline is BM25 + dense search fused into the
   same pipeline. The new facts carry the gain (+15.5 points over the seed KG, p = 0.008); graph structure alone adds
   nothing.
2. **Learning from each query hurts.** Growing the KG from the papers each question retrieves (one of the proposal's main
   ideas) lowers accuracy by 8.3 points (p = 0.007). It is circular: it only reads papers search already found
   (39 of the 101 papers holding the new findings, vs 92 for the offline build).
3. **A benchmark that retrieval can actually move.** On questions built from existing literature the base model alone (GPT-6 Luna)
   scores 94%; on our 101 post-cutoff questions it scores 32%.
4. **Cheap to keep current.** The offline KG costs the same per question as RAG without a KG; the one-time build is
   $24.70 for 56k papers, and incremental updates cost about $0.44 per 1,000 new papers.

## How it works

```
question ─► link entities (scispaCy + SapBERT → UMLS) ─► 2-hop KG paths ─► PPR expansion ┐
                                                                                         ├─ RRF ─► 30 KG facts + 10 abstracts ─► answer (GPT-6 Luna)
                                          BM25 + MedCPT dense search on the question ────┘                                      │
new PubMed papers ─► LLM triple extraction ─► UMLS linking ─► KG (offline, incremental)              verifier labels claims ◄───┘
```

- **KG**: PrimeKG seed mapped to UMLS (4.03M triples, 30 relations); every triple keeps the IDs of the papers
  that state it. LLM-extracted triples enter a *learned* layer and move to *trusted* once 2+ distinct papers state
  them.
- **Forward path** (`biorag/forward/`): link the question to UMLS concepts, rank 2-hop paths (trusted,
  document-backed paths first), turn them into a passage ranking (naive / append / RRF / PPR; PPR is used), and
  fuse with plain BM25 + dense search so the KG adds to search rather than replacing it.
- **Reverse path** (`biorag/kg/`): extract triples from abstracts with an LLM. Two modes:
  - *query-time*: from the abstracts each question retrieves (about 10 LLM calls per question);
  - *offline*: from every new paper once (`biorag/data/build_full_kg.py`); `--base` adds only papers not yet in
    the KG and gives the same KG as a full rebuild.
- **Verifier** (`biorag/verify/`): splits the answer into claims; each is graph-supported, passage-supported
  (judged by GPT-6.1 Terra) or unsupported.
- **Corpus**: 271,891 PubMed abstracts and PMC passages, plus 56,348 abstracts that entered PubMed from
  2026-06-01 to 2026-12-11 (the answer model's cutoff is 2026-05-18).

## Benchmarks

- **bench_v3** (80 questions, pre-cutoff): two-hop paths from PrimeKG. The model answers 94% without retrieval,
  so no setup can show a gain.
- **bench_recent** (101 questions, post-cutoff): hop 1 is a PrimeKG fact; hop 2 is a finding from a recent paper
  whose concept pair is not in PrimeKG, confirmed against the paper by a judge. 65 "drug for D associated with C"
  and 36 "drug for D with benefit in C" questions. Not filtered on retrievability or closed-book correctness.

## Results (bench_recent, GPT-6 Luna answers, GPT-6.1 Terra judges, mean of 3 repeats)

| Setup | Accuracy | Recall@10 | All-hops R@10 | s / question | $ / question |
| --- | --- | --- | --- | --- | --- |
| No retrieval | 32.3% | – | – | ~9.3 | 0.00061 |
| BM25 | 44.2% | 0.178 | 0.030 | ~5.7 | 0.00062 |
| BM25 + dense, no KG | 52.1% | 0.267 | 0.040 | ~5.0 | 0.00057 |
| Seed KG only | 49.2% | 0.267 | 0.040 | ~6.4 | 0.00061 |
| Query-time learning | 43.9% | 0.262 | 0.030 | ~21 | 0.0044 |
| **Offline-updated KG** | **64.7%** | **0.322** | **0.099** | ~4.8 | 0.00054 |

- **Offline KG vs BM25 + dense** (primary, fixed in advance): +12.5 points, better on 24 questions and worse on 9,
  sign test p = 0.014.
- **Offline KG vs seed KG**: +15.5 points (p = 0.008), so the gain comes from the new facts, not graph structure.
- **Query-time learning vs BM25 + dense**: −8.3 points (p = 0.007); a second pass over the same questions does not
  recover it.
- **GPT-6.1 Terra answering** (single run): same direction, +9.9 points over BM25 + dense (p = 0.087, not
  significant).
- **Verifier**: 6.5% of claims unsupported with the offline KG vs 16–18% for the other KG setups.
- **Why learning hurts**: it only reads papers search already retrieved, so it rarely sees the paper with the new
  finding (39 of 101) and, when it does, that paper is already in the context. It learns after answering, and only
  3% of learned facts (52 of 1,748) reach 2 papers and become trusted. Learned facts also shift retrieval slightly
  and can put extraction errors into the context. **Why the offline KG helps**: the KG path leads to the new paper that search on the question
  cannot reach (all-hops recall 0.040 → 0.099).

**Limitations**: 101 questions, one domain, one model family, an LLM judge; no contraindication questions; some
post-cutoff findings can be guessed (32% closed book); the proposal's random-population and naive-verifier
baselines were not run.

## Reproduce and dig deeper

```bash
bash scripts/run_recent.sh            # whole post-cutoff experiment (fetch, corpus, benchmark, KG, runs, compare); ~$45
python -m biorag.eval.compare A B     # paired McNemar test + bootstrap CIs between two runs
python paper/make_figures.py          # report figures
```

| For | See |
| --- | --- |
| Full results, statistics, speed and cost | `biorag/eval/README.md` ("Post-cutoff benchmark") |
| Per-comparison files (incl. which questions flipped) | `results/compare_recent_*.json` |
| Experiment configs | `configs/README.md`, `configs/recent_*.yaml` |
| Module details | `biorag/{data,forward,kg,eval}/README.md` |
| Final report draft and writing guide | `paper/report.tex`, `paper/Writing_Guide.pdf` |
