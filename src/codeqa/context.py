"""Context expansion: follow calls from the top chunks to the definitions they use.

Retrieval finds code that *looks like* the question. Multi-hop questions ("what happens when
a request fails?") also need code that is merely *called by* that code. The symbol table maps
each defined name to the chunk(s) defining it, so a call to `send_handling_auth(...)` in a
retrieved chunk can bring the body of `send_handling_auth` along.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence

from codeqa.chunking import Chunk
from codeqa.ingest.files import file_role

# A name followed by "(", e.g. `foo(`, `self._send(`, `res.json(`; captures the last name.
_CALL_RE = re.compile(r"(?<![\w$])([A-Za-z_$][\w$]*)\s*\(")
_PART_RE = re.compile(r"\s*\(part \d+/\d+\)$")

# Calls that never lead to project code: keywords that take parentheses, and builtins.
_NOT_CALLS = frozenset(
    """
    if elif while for switch catch return function def class super print len str int float
    bool list dict set tuple isinstance issubclass getattr setattr hasattr type range
    enumerate zip map filter sorted reversed min max sum any all iter next open repr
    require import typeof new await async yield lambda with assert del not and or in
    """.split()
)


def defined_names(chunk: Chunk) -> set[str]:
    """Bare names a chunk defines: `Client.send, Client._send` -> {send, _send}."""
    if not chunk.symbol:
        return set()
    names = set()
    for qualified in chunk.symbol.split(", "):
        names.add(_PART_RE.sub("", qualified).rsplit(".", 1)[-1])
    return names


def called_names(text: str) -> list[str]:
    """Names called in `text`, in first-seen order, without keywords, builtins or dunders."""
    seen: dict[str, None] = {}
    for name in _CALL_RE.findall(text):
        if name not in _NOT_CALLS and not name.startswith("__"):
            seen.setdefault(name, None)
    return list(seen)


class SymbolTable:
    """Bare name -> source chunks that define it (tests and docs are left out)."""

    def __init__(self, chunks: Iterable[Chunk]) -> None:
        self._defs: dict[str, list[Chunk]] = defaultdict(list)
        self._qualified: dict[str, set[str]] = defaultdict(set)
        for chunk in chunks:
            if not chunk.symbol or file_role(chunk.span.path) != "source":
                continue
            for qualified in chunk.symbol.split(", "):
                qualified = _PART_RE.sub("", qualified)
                name = qualified.rsplit(".", 1)[-1]
                if chunk not in self._defs[name]:
                    self._defs[name].append(chunk)
                self._qualified[name].add(f"{chunk.span.path}:{qualified}")

    def definitions(self, name: str) -> list[Chunk]:
        return self._defs.get(name, [])

    def ambiguity(self, name: str) -> int:
        """How many distinct things share this name (`send` may be defined on 4 classes)."""
        return len(self._qualified.get(name, ()))


def callee_definitions(
    context: Sequence[Chunk],
    table: SymbolTable,
    relevance: Callable[[Chunk], float],
    *,
    limit: int,
    expand_from: int = 3,
    max_definitions: int = 3,
) -> list[Chunk]:
    """Up to `limit` definitions called from the first `expand_from` context chunks.

    Candidates are ranked by how many of those chunks call them, then by `relevance` to the
    question (BM25), so the order is deterministic and explainable. Names defined in more
    than `max_definitions` places are skipped: following `get(` would pull in noise.
    """
    if limit <= 0:
        return []
    in_context = {c.id for c in context}
    callers: Counter[str] = Counter()
    candidates: dict[str, Chunk] = {}
    for chunk in context[:expand_from]:
        own = defined_names(chunk)
        found: set[str] = set()
        for name in called_names(chunk.text):
            if name in own or table.ambiguity(name) > max_definitions:
                continue
            for definition in table.definitions(name):
                if definition.id not in in_context:
                    found.add(definition.id)
                    candidates[definition.id] = definition
        callers.update(found)
    ranked = sorted(candidates.values(), key=lambda c: (-callers[c.id], -relevance(c), c.id))
    return ranked[:limit]
