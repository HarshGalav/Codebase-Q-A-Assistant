"""The Ollama chat client: request body, options and errors (mocked transport)."""

from __future__ import annotations

import json

import httpx
import pytest

from codeqa.llm import GenerateOptions, LLMError, OllamaLLM


def client_with(handler: httpx.MockTransport, **kw: object) -> OllamaLLM:
    llm = OllamaLLM("http://ollama", **kw)  # type: ignore[arg-type]
    llm._client = httpx.Client(base_url="http://ollama", transport=handler)
    return llm


def test_request_carries_options_schema_and_thread_cap() -> None:
    seen: list[dict[str, object]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        body = {"message": {"content": "{}"}, "prompt_eval_count": 7, "eval_count": 3}
        return httpx.Response(200, json=body)

    llm = client_with(httpx.MockTransport(handle), num_thread=4)
    out = llm.generate("sys", "hi", GenerateOptions(model="m", json_schema={"type": "object"}))
    body = seen[0]
    assert body["format"] == {"type": "object"}
    assert body["options"] == {
        "temperature": 0.0,
        "num_ctx": 8192,
        "num_predict": 512,
        "seed": 0,
        "num_thread": 4,
    }
    assert out.text == "{}" and out.prompt_tokens == 7 and out.completion_tokens == 3


def test_no_thread_cap_by_default_and_errors_are_wrapped() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        assert "num_thread" not in json.loads(request.content)["options"]
        return httpx.Response(500, text="boom")

    with pytest.raises(LLMError, match="m"):
        client_with(httpx.MockTransport(handle)).generate("s", "p", GenerateOptions(model="m"))
