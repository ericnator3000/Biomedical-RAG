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
        self.names = {}
        self._counts = {"trusted": 0, "learned": 0}
        cfg = load()
        self.promotion_threshold = cfg.kg.promotion_threshold
        self.layers = list(cfg.forward.layers)
        self.require_document_evidence = False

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
        self._counts[t.layer] += 1
    
    def _merge(self, existing, incoming):
        """Combines supporting docs and retains highest confidence score"""
        existing.doc_ids = list(dict.fromkeys(existing.doc_ids + incoming.doc_ids))
        existing.confidence = max(existing.confidence, incoming.confidence)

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
        """Gets unique one-hope and two-hop paths; preserved edge directions"""
        if hops not in (1,2):
            raise ValueError("hops must be 1 or 2")
        paths = []
        seen = set()
        for concept in concept_ids:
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
                    for t2 in self._edges(middle, layers):
                        key = (t1.key, t2.key)
                        if t1.key != t2.key and key not in seen:
                            paths.append(Path([t1, t2]))
                            seen.add(key)
        return paths
    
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
    
