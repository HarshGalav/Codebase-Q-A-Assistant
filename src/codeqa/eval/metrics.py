"""Evaluation metrics: pure functions, hand-implemented so each one can be explained and tested.

Relevance is *span overlap*: a retrieved or cited span is relevant if it shares at least one
line with a gold span in the same file. "File-level" variants compare paths only.

Each gold span can be credited at most once. Otherwise a retriever that returns five
overlapping chunks of the same function would look five times better than it is.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from codeqa.spans import Span

Level = Literal["span", "file"]


def _matches(a: Span, b: Span, level: Level) -> bool:
    return a.path == b.path if level == "file" else a.overlaps(b)


def _gold_units(gold: Sequence[Span], level: Level) -> list[Span]:
    """At file level, several gold spans in one file count as one relevant file."""
    if level == "span":
        return list(gold)
    seen: dict[str, Span] = {}
    for g in gold:
        seen.setdefault(g.path, g)
    return list(seen.values())


def _credit(retrieved: Sequence[Span], gold: Sequence[Span], level: Level) -> list[int | None]:
    """For each retrieved item, the index of the first not-yet-credited gold unit it hits."""
    units = _gold_units(gold, level)
    credited: set[int] = set()
    hits: list[int | None] = []
    for r in retrieved:
        hit = next(
            (i for i, g in enumerate(units) if i not in credited and _matches(r, g, level)), None
        )
        if hit is not None:
            credited.add(hit)
        hits.append(hit)
    return hits


# --- Retrieval ------------------------------------------------------------------------------


def recall_at_k(
    retrieved: Sequence[Span], gold: Sequence[Span], k: int, level: Level = "span"
) -> float:
    """Fraction of gold units hit by the top-k retrieved spans."""
    units = _gold_units(gold, level)
    if not units:
        raise ValueError("recall is undefined without gold spans")
    hits = _credit(retrieved[:k], gold, level)
    return sum(h is not None for h in hits) / len(units)


def reciprocal_rank(
    retrieved: Sequence[Span], gold: Sequence[Span], level: Level = "span"
) -> float:
    """1 / rank of the first relevant result (0 if none)."""
    for rank, r in enumerate(retrieved, start=1):
        if any(_matches(r, g, level) for g in gold):
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved: Sequence[Span], gold: Sequence[Span], k: int, level: Level = "span"
) -> float:
    """Binary-relevance nDCG@k; a result is relevant only if it credits a new gold unit."""
    units = _gold_units(gold, level)
    if not units:
        raise ValueError("nDCG is undefined without gold spans")
    hits = _credit(retrieved[:k], gold, level)
    dcg = sum(1.0 / math.log2(rank + 1) for rank, h in enumerate(hits, 1) if h is not None)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(k, len(units)) + 1))
    return dcg / ideal


# --- Citations ------------------------------------------------------------------------------


def citation_validity(cited: Sequence[Span], file_lengths: Mapping[str, int]) -> float | None:
    """Fraction of citations that point at a real file and a real line range in it.

    1 - validity is the hallucinated-citation rate. None when there are no citations.
    """
    if not cited:
        return None
    valid = sum(c.path in file_lengths and c.end <= file_lengths[c.path] for c in cited)
    return valid / len(cited)


def citation_precision(cited: Sequence[Span], gold: Sequence[Span]) -> float | None:
    """Fraction of citations that overlap some gold span. None when there are no citations."""
    if not cited:
        return None
    return sum(any(c.overlaps(g) for g in gold) for c in cited) / len(cited)


def citation_recall(cited: Sequence[Span], gold: Sequence[Span]) -> float:
    """Fraction of gold spans that at least one citation overlaps."""
    if not gold:
        raise ValueError("citation recall is undefined without gold spans")
    return sum(any(c.overlaps(g) for c in cited) for g in gold) / len(gold)


# --- Abstention -----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AbstentionScores:
    precision: float  # of the times we abstained, how often was it right to
    recall: float  # of the unanswerable questions, how many did we abstain on
    f1: float
    false_abstain_rate: float  # of the answerable questions, how many did we wrongly refuse


def abstention_scores(abstained: Sequence[bool], answerable: Sequence[bool]) -> AbstentionScores:
    """Positive class = "should abstain" (the question is unanswerable)."""
    if len(abstained) != len(answerable):
        raise ValueError("abstained and answerable must have the same length")
    tp = sum(a and not ans for a, ans in zip(abstained, answerable, strict=True))
    fp = sum(a and ans for a, ans in zip(abstained, answerable, strict=True))
    fn = sum(not a and not ans for a, ans in zip(abstained, answerable, strict=True))
    n_answerable = sum(answerable)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return AbstentionScores(precision, recall, f1, fp / n_answerable if n_answerable else 0.0)


# --- Judge agreement & latency --------------------------------------------------------------


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Agreement between two raters beyond chance (1 = perfect, 0 = chance level)."""
    if len(a) != len(b) or not a:
        raise ValueError("need two equal-length, non-empty label sequences")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    labels = set(a) | set(b)
    expected = sum((list(a).count(lab) / n) * (list(b).count(lab) / n) for lab in labels)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def percentile(values: Sequence[float], p: float) -> float:
    """Linear-interpolated percentile, p in [0, 100]."""
    if not values:
        raise ValueError("percentile of an empty sequence")
    ordered = sorted(values)
    pos = (len(ordered) - 1) * p / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


# --- Significance -----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BootstrapResult:
    mean_a: float
    mean_b: float
    diff: float  # mean_b - mean_a
    ci_low: float  # 95% interval for diff
    ci_high: float
    p_value: float  # two-sided: how often a resampled diff falls on the other side of zero


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], *, n_resamples: int = 10_000, seed: int = 0
) -> BootstrapResult:
    """Is config B really better than A on the same questions?

    Resamples questions with replacement and recomputes the mean per-question difference.
    Paired, because both configs answered the same questions: that removes the
    question-difficulty variance and makes small eval sets far more informative.
    """
    import numpy as np

    if len(a) != len(b) or not a:
        raise ValueError("need two equal-length, non-empty score lists")
    diffs = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_resamples, len(diffs)))
    means = diffs[idx].mean(axis=1)
    below, above = float((means <= 0).mean()), float((means >= 0).mean())
    return BootstrapResult(
        mean_a=float(np.mean(a)),
        mean_b=float(np.mean(b)),
        diff=float(diffs.mean()),
        ci_low=float(np.percentile(means, 2.5)),
        ci_high=float(np.percentile(means, 97.5)),
        p_value=min(1.0, 2 * min(below, above)),
    )
