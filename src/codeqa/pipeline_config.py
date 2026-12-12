"""Pipeline configuration: one YAML file per experiment, so every result row is reproducible."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ChunkerConfig(_Cfg):
    kind: Literal["lines"] = "lines"
    size: int = Field(40, ge=1)  # lines per chunk
    overlap: int = Field(10, ge=0)


class EmbedderConfig(_Cfg):
    # "ollama" runs on the host GPU (Metal) and shares the runtime with the LLM;
    # "fastembed" runs ONNX on CPU inside the Python process.
    provider: Literal["ollama", "fastembed"] = "ollama"
    model: str = "nomic-embed-text"
    # nomic-embed-text is trained with task prefixes; other models want them empty.
    document_prefix: str = "search_document: "
    query_prefix: str = "search_query: "
    max_chars: int = Field(3000, ge=100)  # truncate long chunks before embedding
    batch_size: int = Field(16, ge=1)


class RetrievalConfig(_Cfg):
    top_k: int = Field(10, ge=1)  # how many chunks retrieval returns (and is scored on)


class GenerationConfig(_Cfg):
    model: str = "qwen2.5-coder:3b"
    context_k: int = Field(5, ge=1)  # how many retrieved chunks go into the prompt
    temperature: float = 0.0
    num_ctx: int = 8192
    max_tokens: int = 512


class PipelineConfig(_Cfg):
    name: str
    description: str = ""
    chunker: ChunkerConfig = ChunkerConfig()
    embedder: EmbedderConfig = EmbedderConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    generation: GenerationConfig = GenerationConfig()

    def index_fingerprint(self) -> str:
        """Identifies an index: changes to chunking or embedding need a rebuild; others don't."""
        payload = json.dumps(
            {"chunker": self.chunker.model_dump(), "embedder": self.embedder.model_dump()},
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:12]

    @classmethod
    def load(cls, path: Path) -> PipelineConfig:
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
