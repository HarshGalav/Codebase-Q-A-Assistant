"""Deterministic stand-ins for the embedding model and the LLM."""

from __future__ import annotations

import re
import zlib
from collections.abc import Callable, Sequence

import numpy as np

from codeqa.index.embedder import Vectors, normalize
from codeqa.llm import GenerateOptions, LLMResult

DIM = 256


class HashingEmbedder:
    """Bag of words hashed into a fixed vector: shared words mean higher cosine similarity."""

    def _vec(self, text: str) -> Vectors:
        v = np.zeros(DIM, np.float32)
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            v[zlib.crc32(tok.encode()) % DIM] += 1.0
        return v

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        if not texts:
            return np.zeros((0, DIM), np.float32)
        return normalize(np.stack([self._vec(t) for t in texts]))

    def embed_query(self, text: str) -> Vectors:
        return normalize(self._vec(text))


class FakeLLM:
    """Returns ``reply(system, prompt)``; records every call for assertions."""

    def __init__(self, reply: Callable[[str, str], str]) -> None:
        self.reply = reply
        self.calls: list[tuple[str, str, GenerateOptions]] = []

    def generate(self, system: str, prompt: str, options: GenerateOptions) -> LLMResult:
        self.calls.append((system, prompt, options))
        return LLMResult(text=self.reply(system, prompt), seconds=0.01, prompt_tokens=len(prompt))
