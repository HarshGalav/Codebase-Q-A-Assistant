"""Text embedding. The Embedder protocol lets tests use a fake instead of a 600 MB model."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
import numpy.typing as npt

Vectors = npt.NDArray[np.float32]


class Embedder(Protocol):
    def embed_documents(self, texts: Sequence[str]) -> Vectors: ...
    def embed_query(self, text: str) -> Vectors: ...


def normalize(vectors: npt.NDArray[Any]) -> Vectors:
    """L2-normalize rows so a dot product is cosine similarity."""
    v = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(v, axis=-1, keepdims=True)
    return cast(Vectors, v / np.maximum(norms, 1e-12))


class OllamaEmbedder:
    """Embeddings from Ollama's /api/embed: uses the GPU on Apple Silicon."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str = "http://localhost:11434",
        batch_size: int = 16,
        document_prefix: str = "",
        query_prefix: str = "",
        num_ctx: int = 2048,
    ) -> None:
        import httpx

        self._client = httpx.Client(base_url=base_url, timeout=600.0)
        self._model, self._batch_size, self._num_ctx = model, batch_size, num_ctx
        self._doc_prefix, self._query_prefix = document_prefix, query_prefix

    def _embed(self, texts: list[str]) -> Vectors:
        resp = self._client.post(
            "/api/embed",
            json={"model": self._model, "input": texts, "options": {"num_ctx": self._num_ctx}},
        )
        resp.raise_for_status()
        return normalize(np.asarray(resp.json()["embeddings"], dtype=np.float32))

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        prefixed = [self._doc_prefix + t for t in texts]
        batches = [
            self._embed(prefixed[i : i + self._batch_size])
            for i in range(0, len(prefixed), self._batch_size)
        ]
        return np.concatenate(batches) if batches else np.zeros((0, 0), np.float32)

    def embed_query(self, text: str) -> Vectors:
        return cast(Vectors, self._embed([self._query_prefix + text])[0])


class FastEmbedEmbedder:
    """ONNX embeddings on CPU via fastembed; the model is downloaded once into cache_dir."""

    def __init__(self, model: str, *, cache_dir: Path, batch_size: int = 16) -> None:
        from fastembed import TextEmbedding  # heavy import: keep it out of module load

        self._model = TextEmbedding(model_name=model, cache_dir=str(cache_dir))
        self._batch_size = batch_size

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        vectors = list(self._model.embed(list(texts), batch_size=self._batch_size))
        return normalize(np.stack(vectors)) if vectors else np.zeros((0, 0), np.float32)

    def embed_query(self, text: str) -> Vectors:
        return cast(Vectors, normalize(np.stack(list(self._model.query_embed(text))))[0])
