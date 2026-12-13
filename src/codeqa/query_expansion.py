"""Query expansion: ask the LLM which identifiers the answer's code probably contains.

"What happens when a payment fails?" shares few words with `PaymentError` or `retry_charge`.
The LLM guesses such names and they are appended to the keyword (BM25) query only. A wrong
guess just matches nothing; the dense query keeps the user's own words.
"""

from __future__ import annotations

import json
import re

from codeqa.llm import LLM, GenerateOptions, LLMError

SYSTEM_PROMPT = (
    "You help search a code repository. Given a developer's question, list identifiers "
    "(function, method, class, variable or config names) and short keywords that the code "
    "answering it most likely contains. Use the naming style of the repository's language. "
    "Do not explain."
)

_SCHEMA = {
    "type": "object",
    "properties": {"terms": {"type": "array", "items": {"type": "string"}}},
    "required": ["terms"],
}
_TERM_RE = re.compile(r"^[A-Za-z_$][\w$.\-]{1,60}$")


def expansion_prompt(question: str, repo: str) -> str:
    return f'Repository: {repo}\nQuestion: {question}\n\nReturn JSON: {{"terms": [...]}}'


def parse_terms(text: str, max_terms: int) -> list[str]:
    """Identifiers from the model's JSON; anything malformed is dropped, never raised."""
    try:
        raw = json.loads(text).get("terms", [])
    except (json.JSONDecodeError, AttributeError):
        return []
    terms: dict[str, None] = {}
    for term in raw if isinstance(raw, list) else []:
        if isinstance(term, str) and _TERM_RE.match(term.strip()):
            terms.setdefault(term.strip(), None)
    return list(terms)[:max_terms]


def expand_query(
    llm: LLM, model: str, question: str, repo: str, *, max_terms: int, max_tokens: int
) -> list[str]:
    try:
        result = llm.generate(
            SYSTEM_PROMPT,
            expansion_prompt(question, repo),
            GenerateOptions(
                model=model,
                temperature=0.0,
                num_ctx=2048,
                max_tokens=max_tokens,
                json_schema=_SCHEMA,
            ),
        )
    except LLMError:
        return []  # expansion is an optimisation: retrieval still works without it
    return parse_terms(result.text, max_terms)
