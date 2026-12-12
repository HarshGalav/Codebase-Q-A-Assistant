"""Retrieval strategies over one repository index: dense, BM25, or both fused with RRF.

Reciprocal Rank Fusion: score(d) = sum over retrievers of 1 / (k + rank(d)). It uses only
ranks, so there is no need to calibrate cosine similarities against BM25 scores, which live
on unrelated scales. A chunk ranked well by both retrievers rises to the top.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from codeqa.index.bm25 import BM25, tokenize
from codeqa.index.embedder import Embedder
from codeqa.index.repo_index import Hit, RepoIndex, document_text
from codeqa.pipeline_config import PipelineConfig


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], k: int = 60
) -> list[tuple[str, float]]:
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class Retriever:
    def __init__(self, config: PipelineConfig, index: RepoIndex, embedder: Embedder) -> None:
        self.config = config
        self.index = index
        self.embedder = embedder
        self._bm25: BM25 | None = None

    @property
    def bm25(self) -> BM25:
        if self._bm25 is None:  # built on first use: ~1s for a few thousand chunks
            docs = [tokenize(document_text(c, self.config)) for c in self.index.chunks]
            self._bm25 = BM25(docs)
        return self._bm25

    def dense(self, question: str, k: int) -> list[Hit]:
        return self.index.search(self.embedder.embed_query(question), k)

    def keyword(self, question: str, k: int) -> list[Hit]:
        return [Hit(self.index.chunks[i], s) for i, s in self.bm25.search(tokenize(question), k)]

    def retrieve(self, question: str) -> list[Hit]:
        cfg = self.config.retrieval
        if cfg.mode == "dense":
            return self.dense(question, cfg.top_k)
        if cfg.mode == "bm25":
            return self.keyword(question, cfg.top_k)
        dense = self.dense(question, cfg.candidates)
        keyword = self.keyword(question, cfg.candidates)
        fused = reciprocal_rank_fusion(
            [[h.chunk.id for h in dense], [h.chunk.id for h in keyword]], k=cfg.rrf_k
        )
        hits = []
        for chunk_id, score in fused[: cfg.top_k]:
            chunk = self.index.get(chunk_id)
            assert chunk is not None
            hits.append(Hit(chunk, score))
        return hits
