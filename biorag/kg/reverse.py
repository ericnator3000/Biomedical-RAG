from biorag.common.config import load
from biorag.common.schema import IngestReport
from biorag.kg.extractor import extract

def ingest(docs, qid, kg, cfg) -> IngestReport:
    """Extracts triples from retrieved docs; updates KG and records no. of added, corroborated and promoted triples"""
    kg.promotion_threshold = cfg.kg.promotion_threshold
    counts = { "added": 0, "corroborated": 0, "promoted": 0}
    seen = set()
    for doc in docs:
        if doc.doc_id in seen:
            continue
        seen.add(doc.doc_id)
        for triple in extract(doc, qid):
            status = kg.add(triple)
            counts[status] += 1
    return IngestReport(**counts)

def populate_random(kg, n_docs, seed, qid) -> IngestReport:
    from biorag.data import corpus
    """Populates graph using reproducibly sampled random docs for comparison with query driven population; using the same extraction and ingestion logic"""
    cfg = load(overrides={
        "kg" : {"promotion_threshold": kg.promotion_threshold}
    })
    docs = corpus.sample(n_docs, seed)
    return ingest(docs, qid, kg, cfg)