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

    @classmethod
    def parse(cls, text: str) -> Span:
        """Inverse of str(): ``path:start-end``."""
        path, _, lines = text.rpartition(":")
        start, _, end = lines.partition("-")
        return cls(path, int(start), int(end or start))

    def __str__(self) -> str:
        return f"{self.path}:{self.start}-{self.end}"
