"""The question-answering pipeline: retrieve relevant chunks, then generate a cited answer."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from codeqa.chunking import Chunk
from codeqa.context import SymbolTable, callee_definitions
from codeqa.generation.naive import SYSTEM_PROMPT, build_prompt, is_abstention, parse_citations
from codeqa.index.embedder import Embedder
from codeqa.index.repo_index import Hit, RepoIndex
from codeqa.llm import LLM, GenerateOptions
from codeqa.pipeline_config import PipelineConfig
from codeqa.rerank import Reranker
from codeqa.retrieval import Retrieval, Retriever
from codeqa.spans import Span


@dataclass(slots=True)
class Answer:
    question: str
    text: str
    citations: list[Span]
    abstained: bool
    hits: list[Hit]  # everything retrieval returned, best first
    context: list[Chunk]  # what the LLM was shown: top hits, then expanded definitions
    n_expanded: int = 0  # how many context chunks came from context expansion
    expansion_terms: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class Context:
    chunks: list[Chunk]
    n_expanded: int


class Pipeline:
    def __init__(
        self,
        config: PipelineConfig,
        index: RepoIndex,
        embedder: Embedder,
        llm: LLM | None = None,
        *,
        reranker: Reranker | None = None,
        repo_name: str = "",
    ) -> None:
        self.config = config
        self.index = index
        self.embedder = embedder
        self.llm = llm
        self.retriever = Retriever(
            config, index, embedder, reranker=reranker, llm=llm, repo_name=repo_name
        )
        self._symbols: SymbolTable | None = None

    @property
    def symbols(self) -> SymbolTable:
        if self._symbols is None:
            self._symbols = SymbolTable(self.index.chunks)
        return self._symbols

    def retrieve(self, question: str) -> list[Hit]:
        return self.retriever.retrieve(question)

    def build_context(self, question: str, hits: list[Hit]) -> Context:
        """Top `context.k` hits, plus definitions they call when expansion is on."""
        cfg = self.config.context
        top = [h.chunk for h in hits[: cfg.k]]
        if cfg.expand_callees == 0:
            return Context(top, 0)
        relevance = self.retriever.keyword_scores(question)
        extra = callee_definitions(
            top,
            self.symbols,
            lambda c: relevance.get(c.id, 0.0),
            limit=cfg.expand_callees,
            expand_from=cfg.expand_from,
            max_definitions=cfg.max_definitions,
        )
        return Context(top + extra, len(extra))

    def prepare(self, question: str) -> tuple[Retrieval, Context]:
        """Everything before generation; also what a retrieval-only eval run scores."""
        t0 = time.perf_counter()
        retrieval = self.retriever.run(question)
        t1 = time.perf_counter()
        context = self.build_context(question, retrieval.hits)
        retrieval.timings["context_s"] = time.perf_counter() - t1
        retrieval.timings["retrieve_s"] = time.perf_counter() - t0
        return retrieval, context

    def answer(self, question: str) -> Answer:
        if self.llm is None:
            raise RuntimeError("this pipeline was built without an LLM (retrieval only)")
        t0 = time.perf_counter()
        retrieval, context = self.prepare(question)
        hits = retrieval.hits
        t1 = time.perf_counter()
        gen = self.config.generation
        result = self.llm.generate(
            SYSTEM_PROMPT,
            build_prompt(question, context.chunks),
            GenerateOptions(
                model=gen.model,
                temperature=gen.temperature,
                num_ctx=gen.num_ctx,
                max_tokens=gen.max_tokens,
            ),
        )
        t2 = time.perf_counter()
        return Answer(
            question=question,
            text=result.text,
            citations=parse_citations(result.text),
            abstained=is_abstention(result.text),
            hits=hits,
            context=context.chunks,
            n_expanded=context.n_expanded,
            expansion_terms=retrieval.expansion_terms,
            timings={
                **retrieval.timings,
                "retrieve_s": t1 - t0,
                "generate_s": t2 - t1,
                "total_s": t2 - t0,
                "prompt_tokens": result.prompt_tokens,
            },
        )
