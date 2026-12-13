"""Phase 4 generation: structured JSON output with citations by block number.

The model sees numbered blocks (`[3] src/pay/charge.py:40-88`) and must return
`{answer, claims: [{text, citations: [3]}], answerable}`, constrained by a JSON schema in
Ollama. A citation is a block number, never a free-text path, so the model cannot cite a
file or line range that is not in its context: the worst it can do is cite the wrong block,
which the verifier and the citation-precision metric then catch.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from codeqa.chunking import Chunk

SYSTEM_PROMPT = """You answer questions about a code repository using ONLY the numbered code \
blocks provided. Do not use outside knowledge about the project.

Return JSON with:
- "answer": a short, direct answer in plain English. Write code identifiers in backticks.
- "claims": the factual statements the answer relies on. Each claim lists in "citations" the \
numbers of the blocks that show it. Every claim must cite at least one block.
- "answerable": true if the blocks contain the answer, false if they do not. When false, say \
in "answer" what is missing and leave "claims" empty.

Never cite a block that does not show what the claim says. If the blocks only partly answer \
the question, answer that part and say what is not shown."""

# Property order matters for a small model: writing the answer and claims first and the
# answerable verdict last lets the verdict depend on what it found, instead of deciding up
# front (Phase 3 showed the 3B model refusing even with the gold code in context).
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "citations": {"type": "array", "items": {"type": "integer"}},
                },
                "required": ["text", "citations"],
            },
        },
        "answerable": {"type": "boolean"},
    },
    "required": ["answer", "claims", "answerable"],
}


@dataclass(slots=True)
class RawClaim:
    text: str
    citations: list[int]  # block numbers exactly as the model wrote them (1-based)


@dataclass(slots=True)
class ParsedAnswer:
    answer: str
    claims: list[RawClaim] = field(default_factory=list)
    answerable: bool = True
    parse_error: bool = False  # output was not the requested JSON (kept as plain text)


def format_blocks(chunks: Sequence[Chunk]) -> str:
    parts = []
    for i, c in enumerate(chunks, start=1):
        where = f"{c.span}" + (f" ({c.kind} {c.symbol})" if c.symbol else "")
        parts.append(f"[{i}] {where}\n```{c.language}\n{c.text}\n```")
    return "\n\n".join(parts)


def build_prompt(question: str, chunks: Sequence[Chunk]) -> str:
    return f"Code blocks:\n\n{format_blocks(chunks)}\n\nQuestion: {question}"


def parse_answer(text: str) -> ParsedAnswer:
    """Read the model's JSON leniently: malformed parts are dropped, never raised."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return ParsedAnswer(answer=text.strip(), parse_error=True)
    if not isinstance(data, dict):
        return ParsedAnswer(answer=text.strip(), parse_error=True)
    claims = []
    for item in data.get("claims") or []:
        if not isinstance(item, dict) or not isinstance(item.get("text"), str):
            continue
        cites = [c for c in item.get("citations") or [] if isinstance(c, int)]
        claims.append(RawClaim(item["text"].strip(), list(dict.fromkeys(cites))))
    answerable = data.get("answerable")
    return ParsedAnswer(
        answer=str(data.get("answer") or "").strip(),
        claims=claims,
        answerable=answerable if isinstance(answerable, bool) else True,
    )
