"""BM25 sparse vectors (fastembed ``Qdrant/bm25``); Qdrant applies IDF at query time.

Keyword matching complements the dense vectors for exact identifiers such as
``HTTPException`` or ``response_model_exclude_unset``.
"""

from __future__ import annotations

from pathlib import Path

from fastembed import SparseTextEmbedding
from qdrant_client import models


class Bm25:
    def __init__(self, cache_dir: Path) -> None:
        self._model = SparseTextEmbedding("Qdrant/bm25", cache_dir=str(cache_dir))

    def documents(self, texts: list[str]) -> list[models.SparseVector]:
        return [
            models.SparseVector(indices=e.indices.tolist(), values=e.values.tolist())
            for e in self._model.embed(texts)
        ]

    def query(self, text: str) -> models.SparseVector:
        e = next(iter(self._model.query_embed(text)))
        return models.SparseVector(indices=e.indices.tolist(), values=e.values.tolist())
