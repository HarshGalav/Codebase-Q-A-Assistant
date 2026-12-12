"""Phase 1 generation: a plain prompt, free-text answer, citations parsed with a regex.

Nothing here stops the model from inventing a path or line range. That is the point:
it is the baseline the structured, verified generator (Phase 4) is measured against.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from codeqa.chunking import Chunk
from codeqa.spans import Span

NOT_FOUND = "NOT_FOUND"

SYSTEM_PROMPT = f"""You are an expert software engineer answering questions about a code repository.
Answer using only the code context provided. Cite every source you rely on in the form
[path/to/file.py:START-END] using the paths and line numbers shown in the context headers.
If the context does not contain the answer, reply with exactly: {NOT_FOUND}"""

# A path must end in a letter-led file extension, so code like `x[1:2]` or an IP:port is
# not mistaken for a citation.
_PATH = r"([\w@+-][\w./@+-]*\.[A-Za-z]\w*)"
_RANGE_SEP = r"\s*(?:-|\u2013|to|through)\s*"
# "path:12-30", "[path:12]", "`path`:L12-L30" (also each item of "[a.py:1-2, b.py:3-4]")
_INLINE_RE = re.compile(_PATH + r"`?\s*:\s*L?(\d+)(?:" + _RANGE_SEP + r"L?(\d+))?")
# prose, as small models tend to write: "in `lib/utils.js` at line 241", "a.py (lines 3 to 9)"
_PROSE_RE = re.compile(
    _PATH + r"`?[^.\n\[\]`:]{0,30}?\blines?\s+L?(\d+)(?:" + _RANGE_SEP + r"L?(\d+))?",
    re.IGNORECASE,
)
_ABSTAIN_RE = re.compile(
    r"\bNOT[_ ]FOUND\b|does not (contain|include|mention|provide|show)|"
    r"(no|not enough|insufficient) (information|context|details)|"
    r"(cannot|can't|unable to) (be )?(find|determine|answer|found|determined)|"
    r"is not (present|shown|included|mentioned|available) in the (provided )?(code|context)",
    re.IGNORECASE,
)


def format_context(chunks: Sequence[Chunk]) -> str:
    parts = []
    for c in chunks:
        parts.append(f"### {c.span}\n```{c.language}\n{c.text}\n```")
    return "\n\n".join(parts)


def build_prompt(question: str, chunks: Sequence[Chunk]) -> str:
    return f"Code context:\n\n{format_context(chunks)}\n\nQuestion: {question}\nAnswer:"


def parse_citations(answer: str) -> list[Span]:
    """Extract every file + line citation in the answer, in order of appearance.

    The prompt asks for ``[path:start-end]``, but small models often cite in prose
    ("in `a.py` at line 12"). Both are parsed: a citation the model *did* make, in whatever
    form, must be scored, otherwise hallucinated line numbers would go unnoticed.
    A reversed range (end < start) is swapped rather than dropped.
    """
    found: list[tuple[int, Span]] = []
    for regex in (_INLINE_RE, _PROSE_RE):
        for m in regex.finditer(answer):
            path, start_s, end_s = m.groups()
            start, end = int(start_s), int(end_s or start_s)
            if start < 1 or end < 1:
                continue
            span = Span(path.removeprefix("./"), min(start, end), max(start, end))
            found.append((m.start(), span))
    return list(dict.fromkeys(span for _, span in sorted(found, key=lambda x: x[0])))


def is_abstention(answer: str) -> bool:
    """Heuristic: did the model decline to answer? (Phase 4 replaces this with a JSON flag.)"""
    stripped = answer.strip()
    if not stripped:
        return True
    head = stripped[:300]  # refusals come first; later hedges don't count as abstaining
    return bool(_ABSTAIN_RE.search(head)) and not parse_citations(stripped)
