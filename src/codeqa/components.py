"""Build pipeline components from a config. Shared by the CLI, the eval runner and the API."""

from __future__ import annotations

from functools import cache

from codeqa.config import get_settings
from codeqa.index.embedder import Embedder, FastEmbedEmbedder, OllamaEmbedder
from codeqa.index.repo_index import Progress, RepoIndex, load_or_build
from codeqa.ingest.fetch import Checkout
from codeqa.llm import OllamaLLM
from codeqa.pipeline import Pipeline
from codeqa.pipeline_config import EmbedderConfig, PipelineConfig
from codeqa.rerank import FastEmbedReranker, Reranker


@cache
def embedder(cfg: EmbedderConfig) -> Embedder:
    settings = get_settings()
    if cfg.provider == "ollama":
        return OllamaEmbedder(
            cfg.model,
            base_url=settings.ollama_url,
            batch_size=cfg.batch_size,
            document_prefix=cfg.document_prefix,
            query_prefix=cfg.query_prefix,
        )
    return FastEmbedEmbedder(cfg.model, cache_dir=settings.models_dir, batch_size=cfg.batch_size)


@cache
def reranker(model: str, batch_size: int) -> Reranker:
    return FastEmbedReranker(model, cache_dir=get_settings().models_dir, batch_size=batch_size)


def pipeline(
    config: PipelineConfig, index: RepoIndex, *, generate: bool, repo_name: str
) -> Pipeline:
    """A pipeline with exactly the components the config switches on."""
    rr = config.retrieval.rerank
    needs_llm = generate or config.retrieval.query_expansion is not None
    return Pipeline(
        config,
        index,
        embedder(config.embedder),
        OllamaLLM(get_settings().ollama_url, num_thread=get_settings().ollama_num_thread)
        if needs_llm
        else None,
        reranker=reranker(rr.model, rr.batch_size) if rr else None,
        repo_name=repo_name,
    )


def open_index(
    checkout: Checkout, config: PipelineConfig, progress: Progress | None = None
) -> RepoIndex:
    """The index of a checkout for this config: loaded from disk, or built and cached."""
    cache_dir = get_settings().index_dir / checkout.repo.slug / checkout.sha
    return load_or_build(
        checkout.path, cache_dir, config, lambda: embedder(config.embedder), progress
    )
