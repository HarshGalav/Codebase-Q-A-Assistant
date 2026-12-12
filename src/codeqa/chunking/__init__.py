"""Splitting source files into retrievable chunks."""

from __future__ import annotations

from dataclasses import dataclass

from codeqa.spans import Span


@dataclass(frozen=True, slots=True)
class Chunk:
    """A contiguous piece of one file: the unit we embed, retrieve and cite."""

    id: str  # stable within an index: "<path>:<start>-<end>"
    span: Span
    text: str  # exactly the source lines, never modified
    language: str
    symbol: str | None = None  # e.g. "Flask.wsgi_app" (AST chunks only)
    kind: str = "lines"  # lines | function | method | class | type | block | module | group

    @classmethod
    def make(
        cls,
        path: str,
        start: int,
        end: int,
        text: str,
        language: str,
        symbol: str | None = None,
        kind: str = "lines",
    ) -> Chunk:
        return cls(f"{path}:{start}-{end}", Span(path, start, end), text, language, symbol, kind)


def contextual_header(chunk: Chunk) -> str:
    """Where this code lives, prepended to the chunk for indexing only (never shown as code).

    A method body on its own does not say which file or class it belongs to; the header
    puts that information into both the embedding and the keyword index.
    """
    lines = [f"File: {chunk.span.path}"]
    if chunk.symbol:
        lines.append(f"{chunk.kind}: {chunk.symbol}")
    return "\n".join(lines) + "\n"
