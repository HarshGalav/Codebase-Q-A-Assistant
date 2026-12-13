"""Deterministic checks on a generated answer: no LLM involved, so fully unit-testable.

1. Every citation must name a block that was in the context. Block numbers map to real chunk
   spans, so a surviving citation always points at a file and line range that exist.
2. Every identifier written in backticks must occur somewhere in the indexed repo. An
   invented `verify_token` is flagged even if the claim cites a real block.
3. A claim is *verified* only if it keeps at least one valid citation and mentions no unknown
   identifier. Unverified claims are kept but labelled, so the UI can show a warning instead
   of silently presenting them as grounded.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from codeqa.chunking import Chunk
from codeqa.generation.grounded import ParsedAnswer
from codeqa.spans import Span

_BACKTICK_RE = re.compile(r"`([^`\n]{1,80})`")
_WORD_RE = re.compile(r"[A-Za-z_$][\w$]*")


class Vocabulary:
    """Every identifier-like word in the indexed code, for "does this name exist?" checks."""

    def __init__(self, texts: Iterable[str]) -> None:
        self._words: set[str] = set()
        for text in texts:
            self._words.update(_WORD_RE.findall(text))

    def knows(self, mention: str) -> bool:
        """A backticked mention is known if every word in it occurs in the repo.

        `Flask.wsgi_app`, `res.json()` and `X-Powered-By` split into words that must each
        exist; numbers and punctuation are ignored. Lenient on purpose: it targets invented
        names, not paraphrase.
        """
        words = _WORD_RE.findall(mention)
        return all(w in self._words for w in words)


def mentions(text: str) -> list[str]:
    return list(dict.fromkeys(m.strip() for m in _BACKTICK_RE.findall(text)))


@dataclass(slots=True)
class VerifiedClaim:
    text: str
    citations: list[Span]  # valid citations only, as file + line spans
    invalid_refs: list[int] = field(default_factory=list)  # block numbers not in context
    unknown_identifiers: list[str] = field(default_factory=list)

    @property
    def verified(self) -> bool:
        return bool(self.citations) and not self.unknown_identifiers


@dataclass(slots=True)
class Verification:
    claims: list[VerifiedClaim]
    unknown_identifiers: list[str]  # in the answer text or any claim
    n_invalid_refs: int

    @property
    def citations(self) -> list[Span]:
        """Spans cited by verified claims, deduplicated, in order of first citation."""
        spans = [s for c in self.claims if c.verified for s in c.citations]
        return list(dict.fromkeys(spans))

    @property
    def n_unverified(self) -> int:
        return sum(not c.verified for c in self.claims)


def verify(parsed: ParsedAnswer, context: Sequence[Chunk], vocab: Vocabulary) -> Verification:
    claims = []
    invalid_total = 0
    unknown_all: dict[str, None] = {}
    for m in mentions(parsed.answer):
        if not vocab.knows(m):
            unknown_all.setdefault(m, None)
    for raw in parsed.claims:
        valid = [context[i - 1].span for i in raw.citations if 1 <= i <= len(context)]
        invalid = [i for i in raw.citations if not 1 <= i <= len(context)]
        unknown = [m for m in mentions(raw.text) if not vocab.knows(m)]
        for m in unknown:
            unknown_all.setdefault(m, None)
        invalid_total += len(invalid)
        claims.append(VerifiedClaim(raw.text, list(dict.fromkeys(valid)), invalid, unknown))
    return Verification(claims, list(unknown_all), invalid_total)
