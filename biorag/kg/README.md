# Reverse Path and Knowledge Graph (Person 3)

## Implementation

| Module | Responsibility |
|---|---|
| `store.py` | KGStore, graph traversal, evidence merging, promotion and Parquet snapshots (C6) |
| `extractor.py` | Biomedical relation extraction (C7) and answer claim extraction (C11) |
| `cache.py` | Concept coverage checking (C9) |
| `reverse.py` | Reverse ingestion (C10) and random population |
| `layer_analysis.py` | Learned/trusted layer statistics |

All public interfaces use the shared types and function signatures from the Biomedical-RAG Build Specs.

## Implementation decisions

- Triple identity is `(head, relation, tail)`.
- Graph traversal considers incoming and outgoing edges while preserving the original triple direction.
- Promotion uses distinct article IDs, not document chunks.
- Confidence merging uses the maximum confidence score.
- Duplicate document IDs do not increase independent corroboration.
- Existing edges return `corroborated` unless promoted, including repeated evidence.
- LLM-extracted triples enter the learned layer.
- Answer claims carry no document IDs and must not be ingested as evidence.
- Entity normalization uses Person 2's `normalize_many()` interface.
- Extraction uses the shared `complete(role="extract", json=True)` client.
- Offline extraction with `qid=None` records costs under `offline_build` while retaining `first_seen_qid=None`.
- Parquet loading and saving use batches to reduce peak memory usage.
- Layer counts are maintained incrementally.

## Integration instructions for Person 5

Initialize the KG using the experiment configuration:

```python
kg = KGStore.load(cfg.kg.seed_path)
kg.promotion_threshold = cfg.kg.promotion_threshold
kg.layers = list(cfg.forward.layers)
```

Initialize Person 2's linker with the experiment configuration before extraction.

The default cache policy follows the written specification. Person 4's proposed document-backed policy is supported through:

```python
kg.require_document_evidence = True
```

This policy should be agreed upon by the team before experiments.

Save the final KG at the end of each experiment:

```python
kg.save(f"runs/{cfg.exp_id}/final_kg.parquet")
```

Reset the shared cost tracker between experiments. LLM calls and tokens are accounted for by the shared client. Entity-normalization time is measured with `cost.timer()`.

## Layer analysis

```bash
python -m biorag.kg.layer_analysis EXP_ID INITIAL_KG FINAL_KG
```

Produces `results/layer_stats.csv` with:

`exp_id, promoted, blocked, learned_total, trusted_total`

Blocked relationships are edges remaining in the learned layer, not confirmed extraction errors.

## Dependencies

Person 1:
- `$BIORAG_DATA/seed_kg.parquet`
- `$BIORAG_DATA/concepts.parquet`
- `$BIORAG_DATA/relations.json`
- `biorag.data.corpus.get`, `ids`, and `sample`
- Shared integration fixture

Person 2:
- `biorag.forward.linker.normalize_many`

Person 5:
- `biorag.common.llm.complete`
- Experiment configuration and pipeline integration
- Final KG snapshots

## Testing

```bash
python -m pytest tests/kg tests/test_common.py -v
```

The unit tests use synthetic documents and mocked LLM, entity-linking and corpus functions.

## Pending validation

- Shared fixture contract tests.
- Real-document extraction precision and relation-direction validation.
- Freeze `PROMPT_VERSION` after extraction testing.
- Full-scale memory and two-hop traversal performance.
- End-to-end query-driven, random and offline experiments.
- Manual analysis of incorrect learned and promoted relationships.

The current extraction prompt is v1 but is not yet frozen.