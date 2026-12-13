"""The question-answering pipeline: retrieve relevant chunks, then generate a cited answer."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from codeqa.chunking import Chunk
from codeqa.context import SymbolTable, callee_definitions
from codeqa.generation import grounded as grounded_prompt
from codeqa.generation.naive import SYSTEM_PROMPT, build_prompt, is_abstention, parse_citations
from codeqa.index.embedder import Embedder
from codeqa.index.repo_index import Hit, RepoIndex
from codeqa.llm import LLM, GenerateOptions
from codeqa.pipeline_config import PipelineConfig
from codeqa.rerank import Reranker
from codeqa.retrieval import Retrieval, Retriever
from codeqa.spans import Span
from codeqa.verify import VerifiedClaim, Vocabulary, verify

GATED_MESSAGE = (
    "I could not find code relevant to this question in the indexed repository, "
    "so I am not answering rather than guessing."
)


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
    signals: dict[str, float] = field(default_factory=dict)  # retrieval confidence
    gated: bool = False  # abstained before generation (low retrieval confidence)
    claims: list[VerifiedClaim] = field(default_factory=list)  # grounded mode only
    unknown_identifiers: list[str] = field(default_factory=list)
    parse_error: bool = False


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
        self._vocab: Vocabulary | None = None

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

    @property
    def vocabulary(self) -> Vocabulary:
        if self._vocab is None:
            self._vocab = Vocabulary(c.text for c in self.index.chunks)
        return self._vocab

    def answer(self, question: str) -> Answer:
        if self.llm is None:
            raise RuntimeError("this pipeline was built without an LLM (retrieval only)")
        gen = self.config.generation
        t0 = time.perf_counter()
        retrieval, context = self.prepare(question)
        t1 = time.perf_counter()
        answer = Answer(
            question=question,
            text="",
            citations=[],
            abstained=False,
            hits=retrieval.hits,
            context=context.chunks,
            n_expanded=context.n_expanded,
            expansion_terms=retrieval.expansion_terms,
            signals=retrieval.signals,
        )
        timings = {**retrieval.timings, "retrieve_s": t1 - t0}
        confidence = retrieval.signals.get("dense_top")
        gate = gen.abstain_below
        if gate is not None and confidence is not None and confidence < gate:
            answer.text = GATED_MESSAGE
            answer.abstained = answer.gated = True
            answer.timings = {**timings, "generate_s": 0.0, "total_s": t1 - t0}
            return answer

        grounded = gen.mode == "grounded"
        result = self.llm.generate(
            grounded_prompt.SYSTEM_PROMPT if grounded else SYSTEM_PROMPT,
            (grounded_prompt.build_prompt if grounded else build_prompt)(question, context.chunks),
            GenerateOptions(
                model=gen.model,
                temperature=gen.temperature,
                num_ctx=gen.num_ctx,
                max_tokens=gen.max_tokens,
                json_schema=grounded_prompt.SCHEMA if grounded else None,
            ),
        )
        t2 = time.perf_counter()
        if grounded:
            parsed = grounded_prompt.parse_answer(result.text)
            check = verify(parsed, context.chunks, self.vocabulary)
            answer.text = parsed.answer
            answer.abstained = not parsed.answerable
            answer.claims = check.claims
            answer.citations = [] if answer.abstained else check.citations
            answer.unknown_identifiers = check.unknown_identifiers
            answer.parse_error = parsed.parse_error
        else:
            answer.text = result.text
            answer.citations = parse_citations(result.text)
            answer.abstained = is_abstention(result.text)
        answer.timings = {
            **timings,
            "generate_s": t2 - t1,
            "total_s": t2 - t0,
            "prompt_tokens": result.prompt_tokens,
        }
        return answer
