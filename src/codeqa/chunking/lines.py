"""Naive baseline chunker: fixed-size windows of lines, blind to code structure.

This is deliberately simple. It is the control that the AST-aware chunker (Phase 2) is
measured against: it happily cuts a function in half or glues the end of one function
to the start of the next.
"""

from __future__ import annotations

from codeqa.chunking import Chunk


def chunk_lines(
    path: str, text: str, language: str, *, size: int = 40, overlap: int = 10
) -> list[Chunk]:
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("need size >= 1 and 0 <= overlap < size")
    lines = text.splitlines()
    chunks: list[Chunk] = []
    step = size - overlap
    for start in range(0, len(lines), step):
        window = lines[start : start + size]
        if not "".join(window).strip():
            continue  # skip windows that are only blank lines
        chunks.append(Chunk.make(path, start + 1, start + len(window), "\n".join(window), language))
        if start + size >= len(lines):
            break
    return chunks
