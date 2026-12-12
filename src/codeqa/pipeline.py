"""The question-answering pipeline: retrieve relevant chunks, then generate a cited answer."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from codeqa.generation.naive import SYSTEM_PROMPT, build_prompt, is_abstention, parse_citations
from codeqa.index.embedder import Embedder
from codeqa.index.repo_index import Hit, RepoIndex
from codeqa.llm import LLM, GenerateOptions
from codeqa.pipeline_config import PipelineConfig
from codeqa.retrieval import Retriever
from codeqa.spans import Span


@dataclass(slots=True)
class Answer:
    question: str
    text: str
    citations: list[Span]
    abstained: bool
    hits: list[Hit]  # everything retrieval returned, best first
    context: list[Hit]  # the subset shown to the LLM
    timings: dict[str, float] = field(default_factory=dict)


class Pipeline:
    def __init__(
        self, config: PipelineConfig, index: RepoIndex, embedder: Embedder, llm: LLM | None = None
    ) -> None:
        self.config = config
        self.index = index
        self.embedder = embedder
        self.llm = llm
        self.retriever = Retriever(config, index, embedder)

    def retrieve(self, question: str) -> list[Hit]:
        return self.retriever.retrieve(question)

    def answer(self, question: str) -> Answer:
        if self.llm is None:
            raise RuntimeError("this pipeline was built without an LLM (retrieval only)")
        t0 = time.perf_counter()
        hits = self.retrieve(question)
        t1 = time.perf_counter()
        context = hits[: self.config.generation.context_k]
        gen = self.config.generation
        result = self.llm.generate(
            SYSTEM_PROMPT,
            build_prompt(question, [h.chunk for h in context]),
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
            context=context,
            timings={
                "retrieve_s": t1 - t0,
                "generate_s": t2 - t1,
                "total_s": t2 - t0,
                "prompt_tokens": result.prompt_tokens,
            },
        )
