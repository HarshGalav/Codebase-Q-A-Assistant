"""Retrieval strategies over one repository index: dense, BM25, or both fused with RRF.

Reciprocal Rank Fusion: score(d) = sum over retrievers of 1 / (k + rank(d)). It uses only
ranks, so there is no need to calibrate cosine similarities against BM25 scores, which live
on unrelated scales. A chunk ranked well by both retrievers rises to the top.
"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

from codeqa.chunking import Chunk
from codeqa.index.bm25 import BM25, tokenize
from codeqa.index.embedder import Embedder
from codeqa.index.repo_index import Hit, RepoIndex, document_text
from codeqa.ingest.files import file_role
from codeqa.llm import LLM
from codeqa.pipeline_config import PipelineConfig
from codeqa.query_expansion import expand_query
from codeqa.rerank import Reranker


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], k: int = 60
) -> list[tuple[str, float]]:
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


@dataclass(slots=True)
class Retrieval:
    hits: list[Hit]
    expansion_terms: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    # Raw retriever confidence (top dense cosine, top BM25 score), used by the abstain gate:
    # fused RRF scores only encode ranks, so they cannot say "nothing here is relevant".
    signals: dict[str, float] = field(default_factory=dict)


class Retriever:
    """Candidate search (dense / BM25 / hybrid), then optional source prior and reranking.

    Stages, each switched on by config so every one is a separate ablation row:
      1. query expansion  (LLM adds likely identifiers to the BM25 query)
      2. search           (dense, BM25, or both fused with RRF)
      3. source prior     (down-weight test and documentation chunks)
      4. rerank           (cross-encoder rescoring of the top candidates)
    """

    def __init__(
        self,
        config: PipelineConfig,
        index: RepoIndex,
        embedder: Embedder,
        *,
        reranker: Reranker | None = None,
        llm: LLM | None = None,
        repo_name: str = "",
    ) -> None:
        self.config = config
        self.index = index
        self.embedder = embedder
        self.reranker = reranker
        self.llm = llm
        self.repo_name = repo_name
        self._bm25: BM25 | None = None
        if config.retrieval.rerank and reranker is None:
            raise ValueError("config asks for reranking but no reranker was given")
        if config.retrieval.query_expansion and llm is None:
            raise ValueError("config asks for query expansion but no LLM was given")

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

    def keyword_scores(self, question: str) -> dict[str, float]:
        """BM25 score of every chunk for the question (used to rank expansion candidates)."""
        scores = self.bm25.scores(tokenize(question))
        return {c.id: float(s) for c, s in zip(self.index.chunks, scores, strict=True)}

    def retrieve(self, question: str) -> list[Hit]:
        return self.run(question).hits

    def run(self, question: str) -> Retrieval:
        cfg = self.config.retrieval
        out = Retrieval(hits=[])
        clock = time.perf_counter()

        def lap(name: str) -> None:
            nonlocal clock
            now = time.perf_counter()
            out.timings[name] = now - clock
            clock = now

        keyword_query = question
        if cfg.query_expansion is not None:
            assert self.llm is not None
            qe = cfg.query_expansion
            out.expansion_terms = expand_query(
                self.llm,
                self.config.generation.model,
                question,
                self.repo_name,
                max_terms=qe.max_terms,
                max_tokens=qe.max_tokens,
            )
            keyword_query = " ".join([question, *out.expansion_terms])
            lap("expand_s")

        # Later stages reorder, so fetch a wider pool than the final top_k when they are on.
        reorders = cfg.rerank is not None or cfg.non_source_weight < 1.0
        pool = max(cfg.top_k, cfg.candidates) if reorders else cfg.top_k
        if cfg.mode == "dense":
            hits = self.dense(question, pool)
            out.signals = _signals(hits, [])
        elif cfg.mode == "bm25":
            hits = self.keyword(keyword_query, pool)
            out.signals = _signals([], hits)
        else:
            dense = self.dense(question, cfg.candidates)
            keyword = self.keyword(keyword_query, cfg.candidates)
            out.signals = _signals(dense, keyword)
            fused = reciprocal_rank_fusion(
                [[h.chunk.id for h in dense], [h.chunk.id for h in keyword]], k=cfg.rrf_k
            )
            hits = [Hit(self._chunk(cid), score) for cid, score in fused[:pool]]
        lap("search_s")

        if cfg.non_source_weight < 1.0:
            hits = apply_source_prior(hits, cfg.non_source_weight)
        if cfg.rerank is not None:
            hits = self._rerank(question, hits)
            lap("rerank_s")
        out.hits = hits[: cfg.top_k]
        return out

    def _chunk(self, chunk_id: str) -> Chunk:
        chunk = self.index.get(chunk_id)
        assert chunk is not None
        return chunk

    def _rerank(self, question: str, hits: list[Hit]) -> list[Hit]:
        rr = self.config.retrieval.rerank
        assert rr is not None and self.reranker is not None
        head, tail = hits[: rr.candidates], hits[rr.candidates :]
        texts = [document_text(h.chunk, self.config)[: rr.max_chars] for h in head]
        scores = self.reranker.score(question, texts)
        by_score = sorted(range(len(head)), key=lambda i: (-scores[i], i))
        if rr.combine == "replace":
            reranked = [Hit(head[i].chunk, scores[i]) for i in by_score]
        else:
            fused = reciprocal_rank_fusion(
                [[h.chunk.id for h in head], [head[i].chunk.id for i in by_score]],
                k=self.config.retrieval.rrf_k,
            )
            reranked = [Hit(self._chunk(cid), score) for cid, score in fused]
        return reranked + tail


def _signals(dense: Sequence[Hit], keyword: Sequence[Hit]) -> dict[str, float]:
    def top(hits: Sequence[Hit], source_only: bool) -> float:
        for h in hits:
            if not source_only or file_role(h.chunk.span.path) == "source":
                return round(h.score, 4)
        return 0.0

    out: dict[str, float] = {}
    if dense:
        out["dense_top"] = top(dense, False)
        out["dense_top_source"] = top(dense, True)
    if keyword:
        out["bm25_top"] = top(keyword, False)
        out["bm25_top_source"] = top(keyword, True)
    return out


def apply_source_prior(hits: Sequence[Hit], weight: float) -> list[Hit]:
    """Multiply the scores of test and doc chunks by `weight` and re-sort (stable).

    Scores must be positive for this to demote (true for RRF, BM25 and, in practice, cosine
    similarity of the top candidates), which is why the prior runs before reranking.
    """
    weighted = [
        Hit(h.chunk, h.score * (1.0 if file_role(h.chunk.span.path) == "source" else weight))
        for h in hits
    ]
    return sorted(weighted, key=lambda h: -h.score)
