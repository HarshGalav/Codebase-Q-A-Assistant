"""Okapi BM25 keyword search with a tokenizer built for code.

Why a code tokenizer: a question says "session cookie", the code says `save_session` and
`SESSION_COOKIE_NAME`, a JS file says `clearCookie`. Splitting identifiers on
snake_case and camelCase (while also keeping the whole identifier) lets those match.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")

STOPWORDS = frozenset(
    # English question words and glue
    "a an and are as at be by can do does for from has have how i if in into is it its of on "
    "or so that the their then there these this to was what when where which who why will "
    "with you your my me we our used use using get gets set sets".split()
    # language keywords that appear everywhere and carry no meaning on their own
    + "self cls def return none null undefined true false var let const function new else elif "
    "not pass import export require module exports typing str int bool dict list".split()
)


def _stem(token: str) -> str:
    """Tiny plural folding ("cookies" -> "cookie"); applied identically to code and queries.

    Deliberately crude: it only has to map a word and its plural to the same token, and
    since queries and code go through the same function, odd stems ("status" stays) are fine.
    """
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for ident in _IDENT_RE.findall(text):
        parts = [p.lower() for piece in ident.split("_") for p in _CAMEL_RE.findall(piece)]
        whole = ident.lower().strip("_")
        if len(parts) > 1 and whole:
            tokens.append(whole)  # keep `save_session` as one token too: exact matches score higher
        tokens.extend(parts or [whole])
    return [_stem(t) for t in tokens if len(t) > 1 and t not in STOPWORDS]


class BM25:
    def __init__(self, documents: Sequence[Sequence[str]], *, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n_docs = len(documents)
        self.doc_len = np.array([len(d) for d in documents], dtype=np.float32)
        self.avg_len = float(self.doc_len.mean()) if self.n_docs else 0.0
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, doc in enumerate(documents):
            for term, tf in Counter(doc).items():
                self.postings[term].append((i, tf))
        self.idf = {
            t: math.log(1 + (self.n_docs - len(p) + 0.5) / (len(p) + 0.5))
            for t, p in self.postings.items()
        }

    def scores(self, query: Sequence[str]) -> npt.NDArray[np.float32]:
        scores = np.zeros(self.n_docs, dtype=np.float32)
        if not self.n_docs:
            return scores
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / max(self.avg_len, 1e-9))
        for term in set(query):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, tf in self.postings[term]:
                scores[i] += idf * tf * (self.k1 + 1) / (tf + norm[i])
        return scores

    def search(self, query: Sequence[str], k: int) -> list[tuple[int, float]]:
        scores = self.scores(query)
        top = np.argsort(-scores, kind="stable")[:k]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0]
