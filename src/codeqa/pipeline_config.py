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
    kind: Literal["lines", "ast"] = "lines"
    size: int = Field(40, ge=1)  # line windows: lines per chunk (also the AST fallback)
    overlap: int = Field(10, ge=0)
    max_lines: int = Field(60, ge=10)  # AST: split definitions longer than this
    min_lines: int = Field(8, ge=1)  # AST: merge neighbours smaller than this ...
    merge_max: int = Field(40, ge=1)  # ... while the merged chunk stays within this
    header: bool = False  # index "File: ... / method: X.y" along with the code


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


class RerankConfig(_Cfg):
    model: str = "jinaai/jina-reranker-v1-tiny-en"
    candidates: int = Field(30, ge=1)  # how many fused candidates the cross-encoder rescores
    max_chars: int = Field(1500, ge=100)  # truncate chunks (the model reads ~512 tokens)
    batch_size: int = Field(8, ge=1)
    # "replace": order by cross-encoder score alone. "fuse": add the cross-encoder ranking
    # as one more ranking in RRF, so it can promote candidates without overruling retrieval.
    combine: Literal["replace", "fuse"] = "replace"


class QueryExpansionConfig(_Cfg):
    max_terms: int = Field(8, ge=1)  # identifiers/keywords the LLM may add to the BM25 query
    max_tokens: int = Field(96, ge=16)


class RetrievalConfig(_Cfg):
    top_k: int = Field(10, ge=1)  # how many chunks retrieval returns (and is scored on)
    mode: Literal["dense", "bm25", "hybrid"] = "dense"
    candidates: int = Field(50, ge=1)  # hybrid: how many each retriever contributes to fusion
    rrf_k: int = Field(60, ge=1)  # Reciprocal Rank Fusion constant
    # Multiply fused scores of test and documentation chunks by this (1.0 = no prior).
    non_source_weight: float = Field(1.0, gt=0.0, le=1.0)
    rerank: RerankConfig | None = None
    query_expansion: QueryExpansionConfig | None = None


class ContextConfig(_Cfg):
    """How retrieved chunks become the LLM's context."""

    k: int = Field(5, ge=1)  # top retrieved chunks shown to the LLM
    # Also add up to this many definitions of functions/classes the top chunks call
    # (from the symbol table), so a call to `send_handling_auth` comes with its body.
    expand_callees: int = Field(0, ge=0)
    expand_from: int = Field(3, ge=1)  # look for calls in the top N context chunks
    max_definitions: int = Field(3, ge=1)  # skip names defined in more places (ambiguous)


class GenerationConfig(_Cfg):
    # naive: free-text prompt, citations parsed by regex (Phase 1 baseline).
    # grounded: JSON output citing numbered blocks, then the deterministic verifier.
    mode: Literal["naive", "grounded"] = "naive"
    model: str = "qwen2.5-coder:3b"
    # Abstain without calling the LLM when the top dense cosine is below this; tuned on dev
    # (`codeqa eval tune-gate`). None disables the gate.
    abstain_below: float | None = None
    temperature: float = 0.0
    num_ctx: int = 8192
    max_tokens: int = 512


class PipelineConfig(_Cfg):
    name: str
    description: str = ""
    chunker: ChunkerConfig = ChunkerConfig()
    embedder: EmbedderConfig = EmbedderConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    context: ContextConfig = ContextConfig()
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
