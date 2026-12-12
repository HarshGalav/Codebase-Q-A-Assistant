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

    @classmethod
    def make(cls, path: str, start: int, end: int, text: str, language: str) -> Chunk:
        return cls(f"{path}:{start}-{end}", Span(path, start, end), text, language)
