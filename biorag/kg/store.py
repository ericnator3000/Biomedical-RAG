import os
from sys import intern
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path as FilePath
import networkx as nx
from biorag.common.config import load
from biorag.common.schema import Path, article_id, Triple

class KGStore:
    def __init__(self):
        self.triples = {}
        self.adjacency = defaultdict(list)
        self.evidence = defaultdict(list)  # concept -> keys of incident triples that have doc_ids
        self.names = {}
        self._counts = {"trusted": 0, "learned": 0}
        self.configure(load())

    def configure(self, cfg) -> "KGStore":
        """Apply a run's config (the harness calls this after load)."""
        kg_cfg = cfg.kg
        self.promotion_threshold = kg_cfg.promotion_threshold
        self.layers = list(cfg.forward.layers)
        # coverage "docs": only edges with supporting documents count as cached knowledge.
        # Seed PrimeKG covers nearly every concept, so "any" would make every query a cache hit.
        self.require_document_evidence = kg_cfg.get("coverage", "docs") == "docs"
        fanout = kg_cfg.get("max_fanout", 50)
        self.max_fanout = None if fanout in (None, 0) else int(fanout)
        return self

    @classmethod
    def load(cls, path:str) -> "KGStore":
        """Loads graph triples from Parquet file with concept names in batches"""
        import pyarrow.parquet as pq
        kg = cls()
        data_dir = FilePath(os.environ.get("BIORAG_DATA", "data_local"))
        path = FilePath(path)
        if not path.is_absolute() and not path.exists():
            path = data_dir / path
        for batch in pq.ParquetFile(path).iter_batches(batch_size=50000):
            for row in batch.to_pylist():
                for field in ("head", "relation", "tail", "layer", "source"):
                    row[field] = intern(row[field])
                row["doc_ids"] = list(dict.fromkeys(row["doc_ids"] or []))
                t = Triple(**row)
                existing = kg.triples.get(t.key)
                if existing is None:
                    kg._insert(t)
                else:
                    kg._merge(existing, t)
                    if t.layer == "trusted":
                        kg._promote(existing)
        concepts = data_dir / "concepts.parquet"
        if concepts.exists():
            for batch in pq.ParquetFile(concepts).iter_batches(columns = ["concept_id", "preferred_name"]):
                for row in batch.to_pylist():
                    kg.names[row["concept_id"]] = row["preferred_name"]
        return kg
    
    def save(self, path: str) -> None:
        """Saves urrent KG in Parquet form using shared schema"""
        import pyarrow as pa
        import pyarrow.parquet as pq
        path = FilePath(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        schema = pa.schema([
            ("head", pa.string()),
            ("relation", pa.string()),
            ("tail", pa.string()),
            ("doc_ids", pa.list_(pa.string())),
            ("confidence", pa.float64()),
            ("layer", pa.string()),
            ("source", pa.string()),
            ("prompt_version", pa.string()),
            ("first_seen_qid", pa.string())
        ])
        with pq.ParquetWriter(path, schema) as writer:
            rows = []
            for t in self.triples.values():
                rows.append(asdict(t))
                if len(rows) == 50000:
                    writer.write_table(
                        pa.Table.from_pylist(rows, schema=schema))
                    rows.clear()
            if rows:
                writer.write_table(pa.Table.from_pylist(rows, schema=schema))

    def _insert(self, t):
        """Inserts a new triple, indexed both endpoints and updates layer count"""
        key = t.key
        self.triples[key] = t
        self.adjacency[t.head].append(key)
        if t.tail != t.head:
            self.adjacency[t.tail].append(key)
        if t.doc_ids:
            self._index_evidence(t)
        self._counts[t.layer] += 1

    def _index_evidence(self, t):
        self.evidence[t.head].append(t.key)
        if t.tail != t.head:
            self.evidence[t.tail].append(t.key)

    def _merge(self, existing, incoming):
        """Combines supporting docs and retains highest confidence score"""
        had_docs = bool(existing.doc_ids)
        existing.doc_ids = list(dict.fromkeys(existing.doc_ids + incoming.doc_ids))
        existing.confidence = max(existing.confidence, incoming.confidence)
        if existing.doc_ids and not had_docs:
            self._index_evidence(existing)

    def _promote(self, t):
        """Moves a learned triple to trusted layer and updates the counts"""
        if t.layer == "learned":
            t.layer = "trusted"
            self._counts["learned"] -= 1
            self._counts["trusted"] += 1
    
    def add(self, t:Triple) -> str:
        """Adds or corroborates a triple; promotes it based on distinct supporting articles"""
        existing = self.triples.get(t.key)
        if existing is None:
            existing = replace(t, doc_ids = list(dict.fromkeys(t.doc_ids)))
            self._insert(existing)
            status = "added"
        else:
            self._merge(existing, t)
            status = "corroborated"
        
        articles = {article_id(d) for d in existing.doc_ids}

        if existing.layer == "learned" and (len(articles) >= self.promotion_threshold):
            self._promote(existing)
            return "promoted"
        return status
    
    def has_edge( self, head, relation, tail, layers) -> Triple | None:
        """Checks if a specific direted relation exists in the requested layers"""
        t = self.triples.get((head, relation, tail))
        if t is not None and t.layer in layers:
            return t
        return None
    
    def _edges(self, concept_id, layers):
        """Retrieves oncident edges of a concept from the specified layers"""
        for key in self.adjacency.get(concept_id, []):
            t = self.triples[key]
            if t.layer in layers:
                yield t 
    
    def neighbors(self, concept_ids, hops:int, layers) -> list[Path]:
        """Gets unique one-hop and two-hop paths; preserves edge directions.

        Second hops out of a node with more than max_fanout edges (PrimeKG hubs) are capped:
        edges back to another query concept (bridges) are always kept, then edges with
        supporting documents, then the remaining edges in insertion order, up to max_fanout.
        """
        if hops not in (1,2):
            raise ValueError("hops must be 1 or 2")
        concepts = list(dict.fromkeys(concept_ids))
        bridges = self._bridge_index(concepts, layers) if hops == 2 else {}
        paths = []
        seen = set()
        for concept in concepts:
            for t1 in self._edges(concept, layers):
                key = (t1.key,)
                if key not in seen:
                    paths.append(Path([t1]))
                    seen.add(key)
                if hops == 2:
                    if t1.head == concept:
                        middle = t1.tail
                    else:
                        middle = t1.head
                    for t2 in self._second_hop(middle, layers, bridges.get(middle, ())):
                        key = (t1.key, t2.key)
                        if t1.key != t2.key and key not in seen:
                            paths.append(Path([t1, t2]))
                            seen.add(key)
        return paths

    def _bridge_index(self, concepts, layers):
        """node -> keys of edges joining it to one of the query concepts."""
        index = defaultdict(list)
        for c in concepts:
            for t in self._edges(c, layers):
                index[t.tail if t.head == c else t.head].append(t.key)
        return index

    def _second_hop(self, middle, layers, bridge_keys):
        keys = self.adjacency.get(middle, [])
        if self.max_fanout is None or len(keys) <= self.max_fanout:
            yield from self._edges(middle, layers)
            return
        emitted = set()
        for key in bridge_keys:
            if key not in emitted:
                emitted.add(key)
                yield self.triples[key]
        n = 0
        for source in (self.evidence.get(middle, []), keys):
            for key in source:
                if n >= self.max_fanout:
                    return
                t = self.triples[key]
                if key not in emitted and t.layer in layers:
                    emitted.add(key)
                    n += 1
                    yield t
    
    def docs_for(self, t:Triple) -> list[str]:
        """Returns doc IDs supporting the given triple"""
        stored = self.triples.get(t.key)
        if stored is None:
            return []
        return list(stored.doc_ids)
    
    def to_networkx(self, layers) -> nx.MultiDiGraph:
        """Converts selected graph layers to a directed NetworkX multigraph"""
        graph = nx.MultiDiGraph()
        for t in self.triples.values():
            if t.layer in layers:
                graph.add_edge(t.head, t.tail, key=t.relation, triple=t)
        return graph
    
    def size(self) -> dict:
        return dict(self._counts)
    
    def name(self, concept_id) -> str:
        return self.names.get(concept_id, concept_id)
    
