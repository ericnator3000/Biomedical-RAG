# Forward path (Person 2)

Question → UMLS concepts → ranked 2-hop KG paths → `k` passages + LLM context.

## For Person 3 (extractor) and Person 5 (verifier): the linker, C5

```python
from biorag.forward.linker import link, normalize, normalize_many

link("Which complication of type 2 diabetes is treated by lisinopril?")
# [LinkedEntity(span='type 2 diabetes', start=22, end=37, concept_id='UMLS:C0011860', score=1.0),
#  LinkedEntity(span='lisinopril', start=52, end=62, concept_id='UMLS:C0065374', score=1.0)]
normalize("Glucophage")                     # 'UMLS:C0025598', or None if below link_threshold
normalize_many(["metformin", "AKI", "xyz"]) # one batched SapBERT call; use this in the extractor
```

The first call loads SapBERT and scispaCy and builds or loads the name index from
`$BIORAG_DATA/concepts.parquet`. To set the threshold from a config, call `get_linker(cfg)`
once at startup.

## For Person 5 (pipeline): the forward entry point, C8

```python
from biorag.forward.forward import run
fr = run(question, qid, kg, cfg)   # ForwardResult(entities, paths, hits, context)
```

- `hits`: exactly `cfg.forward.k` items, best first, unique `doc_id`s.
- The KG is read through `kg.neighbors`, `kg.docs_for` and `kg.name` only.
- Time is logged with `cost.timer(qid, "forward")`.

## Config (`forward:` in `configs/default.yaml`)

| key | default | meaning |
| --- | --- | --- |
| `strategy` | `ppr` | `naive`, `append`, `rrf` or `ppr` |
| `layers` | `[trusted, learned]` | KG layers read |
| `k` | 10 | hits returned |
| `link_threshold` | 0.7 | min SapBERT cosine; tune with `eval_linking` |
| `max_paths` | 200 | 2-hop paths kept after ranking (hub pruning) |
| `append_max_terms` | 15 | expansion terms for `append` (MedCPT query limit is 64 tokens) |
| `rrf_max_paths` / `rrf_k` | 20 / 60 | per-path searches fused by RRF |
| `ppr_alpha` | 0.85 | PageRank damping |
| `max_context_tokens` / `max_fact_lines` | 3000 / 30 | context budget |
| `fuse_query` | true | RRF the strategy's hits with BM25 + dense on the question (control: `retrieval.mode: fusion`) |
| `evidence_first` | promoted | rank paths with doc-backed edges first: `promoted` (corroborated by >= 2 articles), `all` (any, even one paper), `off` |
| `mark_learned` | false | tag unpromoted learned facts in the context as `(learned from N papers, unverified)` |

Experiment configs: `configs/fwd_{naive,append,rrf,ppr}.yaml`.

## Data it reads

All met by `biorag.data` (Person 1): `retrieval.bm25_search / dense_search / encode_query / doc_embeddings`,
`corpus.get`, and `$BIORAG_DATA/concepts.parquet`. `backend.py` uses `doc_embeddings` when present.

## Commands

```bash
python -m biorag.forward.build_linker_index         # prebuild the SapBERT index (GPU, once)
python -m biorag.forward.eval_linking --bench bench  # threshold sweep on splits.json["dev"], by recall_named
pytest tests/forward -m "not models"                # fast tests on fakes (~1 s)
pytest tests/forward -m models                      # real SapBERT + scispaCy (~1 min)
```

Unit tests run against `tests/fakes.py` (FakeKGStore, FakeBackend) so they stay fast and need no data;
`tests/forward/test_contract_fixture.py` (marked `models`) runs the real linker, retrieval and `KGStore` on
`tests/fixtures/`. `recall_named` is the share of each dev question's two named chain endpoints that `link()`
finds; the bridge answer is deliberately not in the question.
