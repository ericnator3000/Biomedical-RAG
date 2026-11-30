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

Experiment configs: `configs/fwd_{naive,append,rrf,ppr}.yaml`.

## Needs from Person 1

- `biorag.data.retrieval`: `bm25_search`, `dense_search`, `encode_query`, and ideally
  `doc_embeddings(doc_ids) -> np.ndarray` for PPR. Without `doc_embeddings`, `backend.py` reads
  `dense.npy` and `dense_ids.json` directly.
- `biorag.data.corpus.get(doc_id) -> Doc`.
- `$BIORAG_DATA/concepts.parquet`.

## Commands

```bash
python -m biorag.forward.build_linker_index         # prebuild the SapBERT index (GPU, once)
python -m biorag.forward.eval_linking --dev 30      # threshold sweep on bench/questions.jsonl
pytest tests/forward -m "not models"                # fast tests on fakes (~1 s)
pytest tests/forward -m models                      # real SapBERT + scispaCy (~1 min)
```

Tests run against `tests/fakes.py` (FakeKGStore, FakeBackend). Delete each fake once the real
module lands.
