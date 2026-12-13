"""API and service: indexing lifecycle, asking, citation code, errors. No network, no Ollama."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from codeqa.api import create_app
from codeqa.index.repo_index import RepoIndex, build_index
from codeqa.ingest.fetch import Checkout, RepoRef
from codeqa.pipeline import Pipeline
from codeqa.pipeline_config import PipelineConfig
from codeqa.service import QAService
from tests.fakes import FakeLLM, HashingEmbedder

FIXTURE = Path(__file__).parents[1] / "fixtures" / "sample_repo"
CONFIG = PipelineConfig.model_validate(
    {
        "name": "api",
        "chunker": {"kind": "ast", "header": True, "min_lines": 1, "max_lines": 10},
        "retrieval": {"mode": "hybrid", "top_k": 5, "candidates": 20},
        "context": {"k": 2},
        "generation": {"mode": "grounded"},
    }
)


def reply(system: str, prompt: str) -> str:
    return json.dumps(
        {
            "answer": "Passwords are hashed by `hash_password`.",
            "claims": [
                {"text": "`hash_password` uses sha256", "citations": [1]},
                {"text": "it calls `bcrypt_check`", "citations": [2]},
            ],
            "answerable": True,
        }
    )


def fake_fetch(ref: RepoRef, repos_dir: Path) -> Checkout:
    if ref.name == "broken":
        raise RuntimeError("clone failed")
    return Checkout(ref, "a" * 40, FIXTURE)


def fake_open_index(checkout: Checkout, config: PipelineConfig, progress: Any) -> RepoIndex:
    index = build_index(FIXTURE, config, HashingEmbedder())
    progress(len(index.chunks), len(index.chunks))
    return index


def fake_pipeline(
    config: PipelineConfig, index: RepoIndex, *, generate: bool, repo_name: str
) -> Pipeline:
    return Pipeline(config, index, HashingEmbedder(), FakeLLM(reply), repo_name=repo_name)


@pytest.fixture
def service() -> QAService:
    return QAService(
        CONFIG, fetch=fake_fetch, open_index=fake_open_index, make_pipeline=fake_pipeline
    )


@pytest.fixture
def client(service: QAService, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.delenv("CODEQA_PRELOAD", raising=False)
    with TestClient(create_app(service)) as c:
        yield c


def test_index_then_ask_returns_verified_citations_with_code(
    client: TestClient, service: QAService
) -> None:
    r = client.post("/repos", json={"repo": "https://github.com/acme/app"})
    assert r.status_code == 202 and r.json()["id"] == "acme__app"
    service.wait()
    status = client.get("/repos/acme__app").json()
    assert status["status"] == "ready" and status["progress"] == 1.0 and status["n_chunks"] > 0
    assert status["sha"] == "a" * 40

    a = client.post("/repos/acme__app/ask", json={"question": "How are passwords hashed?"})
    assert a.status_code == 200
    body = a.json()
    assert body["answerable"] and not body["gated"]
    first, second = body["claims"]
    assert first["verified"] and not second["verified"]
    assert second["unknown_identifiers"] == ["bcrypt_check"]
    cite = first["citations"][0]
    expected = (FIXTURE / cite["path"]).read_text().splitlines()[cite["start"] - 1 : cite["end"]]
    assert cite["code"] == "\n".join(expected)
    assert body["context"][0] == f"{cite['path']}:{cite['start']}-{cite['end']}"
    assert "total_s" in body["timings"]


def test_asking_before_ready_or_unknown_repo(client: TestClient) -> None:
    assert client.post("/repos/nope__nope/ask", json={"question": "hello?"}).status_code == 409
    assert client.get("/repos/nope__nope").status_code == 404


def test_invalid_repo_and_question_are_rejected(client: TestClient) -> None:
    assert client.post("/repos", json={"repo": "not a repo"}).status_code == 422
    assert client.post("/repos/x/ask", json={"question": ""}).status_code == 422


def test_indexing_failure_is_reported(client: TestClient, service: QAService) -> None:
    client.post("/repos", json={"repo": "acme/broken"})
    service.wait()
    state = client.get("/repos/acme__broken").json()
    assert state["status"] == "error" and "clone failed" in state["error"]
    assert [r["id"] for r in client.get("/repos").json()] == ["acme__broken"]


def test_preload_indexes_repositories_on_startup(
    service: QAService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODEQA_PRELOAD", "acme/app, acme/other")
    with TestClient(create_app(service)) as c:
        service.wait()
        assert {r["id"] for r in c.get("/repos").json()} == {"acme__app", "acme__other"}


def test_health_reports_unreachable_ollama(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CODEQA_OLLAMA_URL", "http://127.0.0.1:9")  # nothing listens here
    body = client.get("/health").json()
    assert body["ok"] is False and body["ollama"] == "unreachable"
