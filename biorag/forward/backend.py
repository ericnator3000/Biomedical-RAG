"""Adapter over Person 1's data modules (retrieval + corpus).

The forward path calls only this object, so tests can swap in fakes with set_backend()
and nothing here changes when Person 1's modules land.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from biorag.common.schema import Doc, Hit


class Backend(Protocol):
    def bm25_search(self, text: str, k: int) -> list[Hit]: ...
    def dense_search(self, text: str, k: int) -> list[Hit]: ...
    def encode_query(self, text: str) -> np.ndarray: ...
    def get_doc(self, doc_id: str) -> Doc: ...
    def doc_embeddings(self, doc_ids: Sequence[str]) -> np.ndarray:
        """(len(doc_ids), d) MedCPT Article embeddings; zero rows for unknown IDs."""


class DataBackend:
    """Default backend: biorag.data.retrieval and biorag.data.corpus (Person 1)."""

    def __init__(self):
        from biorag.data import corpus, retrieval  # imported lazily: owned by Person 1

        self.retrieval = retrieval
        self.corpus = corpus
        self._emb = None
        self._row: dict[str, int] | None = None

    def bm25_search(self, text, k):
        return self.retrieval.bm25_search(text, k)

    def dense_search(self, text, k):
        return self.retrieval.dense_search(text, k)

    def encode_query(self, text):
        return np.asarray(self.retrieval.encode_query(text), dtype=np.float32).reshape(-1)

    def get_doc(self, doc_id):
        return self.corpus.get(doc_id)

    def doc_embeddings(self, doc_ids):
        if hasattr(self.retrieval, "doc_embeddings"):  # preferred once Person 1 adds it
            return np.asarray(self.retrieval.doc_embeddings(list(doc_ids)), dtype=np.float32)
        # Fallback: memory-map Person 1's spec'd output files directly.
        if self._emb is None:
            from biorag.forward.linker import data_dir

            d = Path(data_dir())
            self._emb = np.load(d / "dense.npy", mmap_mode="r")
            ids = json.loads((d / "dense_ids.json").read_text(encoding="utf-8"))
            self._row = {doc_id: i for i, doc_id in enumerate(ids)}
        out = np.zeros((len(doc_ids), self._emb.shape[1]), dtype=np.float32)
        for j, doc_id in enumerate(doc_ids):
            i = self._row.get(doc_id)
            if i is not None:
                out[j] = self._emb[i]
        return out


_BACKEND: Backend | None = None


def get_backend() -> Backend:
    global _BACKEND
    if _BACKEND is None:
        _BACKEND = DataBackend()
    return _BACKEND


def set_backend(backend: Backend | None) -> None:
    global _BACKEND
    _BACKEND = backend
