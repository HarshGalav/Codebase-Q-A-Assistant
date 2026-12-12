"""A location in a repository: the unit that retrieval returns and citations point at."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Span:
    """An inclusive, 1-based line range within one file (path is repo-relative, POSIX)."""

    path: str
    start: int
    end: int

    def __post_init__(self) -> None:
        if self.start < 1 or self.end < self.start:
            raise ValueError(f"invalid span {self.path}:{self.start}-{self.end}")

    def overlaps(self, other: Span) -> bool:
        return self.path == other.path and self.start <= other.end and other.start <= self.end

    def __str__(self) -> str:
        return f"{self.path}:{self.start}-{self.end}"
