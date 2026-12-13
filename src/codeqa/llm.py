"""LLM access. Ollama in production; tests pass any object with the same `generate` method."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Protocol

import httpx


@dataclass(frozen=True, slots=True)
class LLMResult:
    text: str
    seconds: float
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass(frozen=True, slots=True)
class GenerateOptions:
    model: str
    temperature: float = 0.0
    num_ctx: int = 8192
    max_tokens: int = 512
    json_schema: dict[str, Any] | None = None  # constrain output to this schema


class LLM(Protocol):
    def generate(self, system: str, prompt: str, options: GenerateOptions) -> LLMResult: ...


class LLMError(RuntimeError):
    pass


class OllamaLLM:
    """Minimal client for Ollama's /api/chat (non-streaming, deterministic seed)."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        timeout: float = 600.0,
        num_thread: int | None = None,
    ) -> None:
        self._client = httpx.Client(base_url=base_url, timeout=timeout)
        self._num_thread = num_thread

    def generate(self, system: str, prompt: str, options: GenerateOptions) -> LLMResult:
        body: dict[str, Any] = {
            "model": options.model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "options": {
                "temperature": options.temperature,
                "num_ctx": options.num_ctx,
                "num_predict": options.max_tokens,
                "seed": 0,
            },
        }
        if self._num_thread is not None:
            body["options"]["num_thread"] = self._num_thread
        if options.json_schema is not None:
            body["format"] = options.json_schema
        started = time.perf_counter()
        try:
            resp = self._client.post("/api/chat", json=body)
            resp.raise_for_status()
        except httpx.HTTPError as e:
            raise LLMError(f"Ollama request failed ({options.model}): {e}") from e
        data = resp.json()
        return LLMResult(
            text=data["message"]["content"],
            seconds=time.perf_counter() - started,
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
        )
