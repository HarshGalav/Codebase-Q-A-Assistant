"""REST API: index a GitHub repository, then ask questions about it.

    POST /repos            {"repo": "owner/name[@ref]"}  start indexing (background)
    GET  /repos            all repositories and their indexing status
    GET  /repos/{id}       one repository's status and progress
    POST /repos/{id}/ask   {"question": "..."}  grounded answer with verified citations
    GET  /health           is Ollama reachable, are the models there

Run: uvicorn codeqa.api:app  (config from CODEQA_CONFIG, default configs/default.yaml)
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from codeqa.config import get_settings
from codeqa.pipeline import Answer
from codeqa.pipeline_config import PipelineConfig
from codeqa.service import QAService, RepoNotReady, RepoState, Status
from codeqa.spans import Span


class AddRepo(BaseModel):
    repo: str = Field(examples=["pallets/flask", "https://github.com/encode/httpx"])


class RepoOut(BaseModel):
    id: str
    repo: str
    status: Status
    sha: str | None
    progress: float  # 0..1 while indexing
    n_chunks: int
    error: str | None

    @classmethod
    def of(cls, s: RepoState) -> RepoOut:
        progress = 1.0 if s.status is Status.READY else (s.done / s.total if s.total else 0.0)
        return cls(
            id=s.id,
            repo=s.repo,
            status=s.status,
            sha=s.sha,
            progress=round(progress, 3),
            n_chunks=s.n_chunks,
            error=s.error,
        )


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


class CitationOut(BaseModel):
    path: str
    start: int
    end: int
    code: str


class ClaimOut(BaseModel):
    text: str
    verified: bool
    citations: list[CitationOut]
    unknown_identifiers: list[str]


class AnswerOut(BaseModel):
    answer: str
    answerable: bool
    gated: bool  # refused before generation: retrieval found nothing relevant enough
    claims: list[ClaimOut]
    unknown_identifiers: list[str]
    context: list[str]  # what the model was shown, as path:start-end
    timings: dict[str, float]


def _answer_out(service: QAService, repo_id: str, a: Answer) -> AnswerOut:
    def cite(span: Span) -> CitationOut:
        return CitationOut(
            path=span.path, start=span.start, end=span.end, code=service.code(repo_id, span)
        )

    return AnswerOut(
        answer=a.text,
        answerable=not a.abstained,
        gated=a.gated,
        claims=[
            ClaimOut(
                text=c.text,
                verified=c.verified,
                citations=[cite(s) for s in c.citations],
                unknown_identifiers=c.unknown_identifiers,
            )
            for c in a.claims
        ],
        unknown_identifiers=a.unknown_identifiers,
        context=[str(c.span) for c in a.context],
        timings={k: round(v, 3) for k, v in a.timings.items()},
    )


def create_app(service: QAService | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if service is None:
            config_path = Path(os.environ.get("CODEQA_CONFIG", "configs/default.yaml"))
            app.state.service = QAService(PipelineConfig.load(config_path))
        else:
            app.state.service = service
        for spec in filter(None, os.environ.get("CODEQA_PRELOAD", "").split(",")):
            app.state.service.add_repo(spec.strip())  # e.g. the demo repository
        yield

    app = FastAPI(title="Codebase Q&A", version="0.1.0", lifespan=lifespan)

    def svc() -> QAService:
        s: QAService = app.state.service
        return s

    @app.post("/repos", status_code=202)
    def add_repo(body: AddRepo) -> RepoOut:
        try:
            return RepoOut.of(svc().add_repo(body.repo))
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    @app.get("/repos")
    def list_repos() -> list[RepoOut]:
        return [RepoOut.of(s) for s in svc().repos()]

    @app.get("/repos/{repo_id}")
    def get_repo(repo_id: str) -> RepoOut:
        state = svc().repo(repo_id)
        if state is None:
            raise HTTPException(404, f"unknown repository {repo_id!r}")
        return RepoOut.of(state)

    @app.post("/repos/{repo_id}/ask")
    async def ask(repo_id: str, body: Question) -> AnswerOut:
        try:
            # generation takes seconds: keep the event loop free for status polling
            answer = await run_in_threadpool(svc().ask, repo_id, body.question)
        except RepoNotReady as e:
            raise HTTPException(409, f"repository {repo_id!r} is not indexed yet") from e
        return _answer_out(svc(), repo_id, answer)

    @app.get("/health")
    def health() -> dict[str, object]:
        cfg = svc().config
        needed = {cfg.embedder.model, cfg.generation.model}
        try:
            tags = httpx.get(f"{get_settings().ollama_url}/api/tags", timeout=3).json()
            have = {m["name"].removesuffix(":latest") for m in tags.get("models", [])}
        except (httpx.HTTPError, ValueError):
            return {"ok": False, "ollama": "unreachable", "missing_models": sorted(needed)}
        missing = sorted(m for m in needed if m.removesuffix(":latest") not in have)
        return {"ok": not missing, "ollama": "ok", "missing_models": missing}

    return app


app = create_app()
