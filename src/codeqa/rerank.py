"""Cross-encoder reranking: score each (question, chunk) pair jointly.

A bi-encoder (the embedder) encodes question and chunk separately and compares vectors, so it
can search thousands of chunks in milliseconds but never sees the two texts together. A
cross-encoder reads both at once, which is far more accurate and far too slow for a whole
repo. So retrieval casts a wide net (hybrid search) and the cross-encoder reorders only the
top few dozen candidates.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol


class Reranker(Protocol):
    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        """Relevance of each document to the query; higher is better, scale is model-specific."""
        ...


class FastEmbedReranker:
    """ONNX cross-encoder on CPU via fastembed (model downloaded once into ``cache_dir``)."""

    def __init__(self, model: str, cache_dir: Path | None = None, batch_size: int = 8) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model_name = model
        self.batch_size = batch_size
        self._model = TextCrossEncoder(
            model, cache_dir=str(cache_dir) if cache_dir else None, threads=None
        )

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        if not documents:
            return []
        return [
            float(s) for s in self._model.rerank(query, list(documents), batch_size=self.batch_size)
        ]
