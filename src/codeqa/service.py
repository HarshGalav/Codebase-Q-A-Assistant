"""The application layer behind the API: index repositories in the background, answer questions.

One worker thread indexes repositories one at a time (embedding is the heavy step and the
target machine has 8 GB of RAM). State is in memory; indexes are on disk, so a restart
rediscovers every repository that was already indexed with the current config.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from codeqa import components
from codeqa.config import get_settings
from codeqa.index.repo_index import RepoIndex
from codeqa.ingest.fetch import Checkout, RepoRef, fetch_repo
from codeqa.ingest.files import read_text
from codeqa.pipeline import Answer, Pipeline
from codeqa.pipeline_config import PipelineConfig
from codeqa.spans import Span

log = logging.getLogger(__name__)


class Status(StrEnum):
    QUEUED = "queued"
    CLONING = "cloning"
    INDEXING = "indexing"
    READY = "ready"
    ERROR = "error"


@dataclass(slots=True)
class RepoState:
    id: str  # owner__name
    repo: str  # owner/name as given (with @ref if any)
    status: Status = Status.QUEUED
    sha: str | None = None
    done: int = 0  # chunks embedded so far
    total: int = 0
    n_chunks: int = 0
    error: str | None = None
    _pipeline: Pipeline | None = field(default=None, repr=False)
    _checkout: Checkout | None = field(default=None, repr=False)


class RepoNotReady(RuntimeError):
    pass


class QAService:
    def __init__(
        self,
        config: PipelineConfig,
        *,
        fetch: Callable[[RepoRef, Path], Checkout] = fetch_repo,
        open_index: Callable[..., RepoIndex] = components.open_index,
        make_pipeline: Callable[..., Pipeline] = components.pipeline,
    ) -> None:
        self.config = config
        self._fetch = fetch
        self._open_index = open_index
        self._make_pipeline = make_pipeline
        self._repos: dict[str, RepoState] = {}
        self._lock = threading.Lock()
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="indexer")

    # -- repositories -------------------------------------------------------------------

    def add_repo(self, spec: str) -> RepoState:
        ref = RepoRef.parse(spec)  # raises ValueError on anything that is not a GitHub repo
        with self._lock:
            current = self._repos.get(ref.slug)
            if current and current.status not in (Status.ERROR, Status.READY):
                return current  # already queued or in progress
            state = RepoState(
                id=ref.slug, repo=f"{ref.owner}/{ref.name}" + (f"@{ref.ref}" if ref.ref else "")
            )
            self._repos[ref.slug] = state
        self._worker.submit(self._index, state, ref)
        return state

    def repos(self) -> list[RepoState]:
        with self._lock:
            return sorted(self._repos.values(), key=lambda s: s.id)

    def repo(self, repo_id: str) -> RepoState | None:
        with self._lock:
            return self._repos.get(repo_id)

    def wait(self) -> None:
        """Block until queued indexing jobs finish (tests and scripts)."""
        self._worker.submit(lambda: None).result()

    def _index(self, state: RepoState, ref: RepoRef) -> None:
        try:
            state.status = Status.CLONING
            checkout = self._fetch(ref, get_settings().repos_dir)
            state.sha = checkout.sha
            state.status = Status.INDEXING

            def progress(done: int, total: int) -> None:
                state.done, state.total = done, total

            index = self._open_index(checkout, self.config, progress)
            state._checkout = checkout
            state._pipeline = self._make_pipeline(
                self.config, index, generate=True, repo_name=f"{ref.owner}/{ref.name}"
            )
            state.n_chunks = state.total = state.done = len(index.chunks)
            state.status = Status.READY
        except Exception as e:  # surfaced to the user through the repo's status
            log.exception("indexing %s failed", state.repo)
            state.status, state.error = Status.ERROR, str(e)

    # -- questions ----------------------------------------------------------------------

    def ask(self, repo_id: str, question: str) -> Answer:
        state = self.repo(repo_id)
        if state is None or state.status is not Status.READY or state._pipeline is None:
            raise RepoNotReady(repo_id)
        return state._pipeline.answer(question)

    def code(self, repo_id: str, span: Span) -> str:
        """The exact source lines of a span, for showing citations."""
        state = self.repo(repo_id)
        if state is None or state._checkout is None:
            raise RepoNotReady(repo_id)
        lines = read_text(state._checkout.path, span.path).splitlines()
        return "\n".join(lines[span.start - 1 : span.end])
