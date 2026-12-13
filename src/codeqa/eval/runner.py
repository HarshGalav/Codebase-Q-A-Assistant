"""Run a pipeline config over the eval set and score it.

Every per-question record (retrieved spans, raw answer, citations, timings) is saved, so a
run can be re-scored later. In particular, the calibrated LLM judge (Phase 4) is applied
to every past run's stored answers, which keeps the answer-quality column comparable.
"""

from __future__ import annotations

import hashlib
import statistics
import subprocess
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from codeqa.eval.dataset import Question
from codeqa.eval.gold import resolve_question
from codeqa.eval.metrics import (
    abstention_scores,
    citation_precision,
    citation_recall,
    ndcg_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank,
)
from codeqa.pipeline import Pipeline
from codeqa.spans import Span


@dataclass(slots=True)
class Record:
    id: str
    repo: str
    type: str
    answerable: bool
    gold: list[str]
    retrieved: list[str]
    scores: list[float]
    context: list[str] = field(default_factory=list)  # spans shown (or that would be) to the LLM
    n_expanded: int = 0
    expansion_terms: list[str] = field(default_factory=list)
    answer: str | None = None
    citations: list[str] = field(default_factory=list)
    abstained: bool | None = None
    timings: dict[str, float] = field(default_factory=dict)
    signals: dict[str, float] = field(default_factory=dict)
    gated: bool = False
    # grounded mode: [{text, citations, verified, unknown_identifiers, invalid_refs}]
    claims: list[dict[str, Any]] = field(default_factory=list)
    unknown_identifiers: list[str] = field(default_factory=list)
    parse_error: bool = False


def evaluate_question(
    q: Question, repo_root: Path, pipeline: Pipeline, *, generate: bool
) -> Record:
    gold = resolve_question(q, repo_root).spans if q.answerable else []
    record = Record(
        id=q.id,
        repo=q.repo,
        type=q.type.value,
        answerable=q.answerable,
        gold=[str(g) for g in gold],
        retrieved=[],
        scores=[],
    )
    if generate:
        answer = pipeline.answer(q.question)
        hits, context, n_expanded = answer.hits, answer.context, answer.n_expanded
        terms, timings = answer.expansion_terms, answer.timings
        signals = answer.signals
        record.answer = answer.text
        record.citations = [str(c) for c in answer.citations]
        record.abstained = answer.abstained
        record.gated = answer.gated
        record.claims = [
            {
                "text": c.text,
                "citations": [str(s) for s in c.citations],
                "verified": c.verified,
                "unknown_identifiers": c.unknown_identifiers,
                "invalid_refs": c.invalid_refs,
            }
            for c in answer.claims
        ]
        record.unknown_identifiers = answer.unknown_identifiers
        record.parse_error = answer.parse_error
    else:
        retrieval, ctx = pipeline.prepare(q.question)
        hits, context, n_expanded = retrieval.hits, ctx.chunks, ctx.n_expanded
        terms, timings, signals = retrieval.expansion_terms, retrieval.timings, retrieval.signals
    record.retrieved = [str(h.chunk.span) for h in hits]
    record.scores = [round(h.score, 4) for h in hits]
    record.context = [str(c.span) for c in context]
    record.n_expanded = n_expanded
    record.expansion_terms = terms
    record.timings = {k: round(v, 3) for k, v in timings.items()}
    record.signals = signals
    return record


def _mean(values: Iterable[float]) -> float | None:
    vals = list(values)
    return round(statistics.fmean(vals), 4) if vals else None


def aggregate(records: Sequence[Record], file_lengths: dict[str, dict[str, int]]) -> dict[str, Any]:
    """Turn per-question records into the metrics reported in RESULTS.md.

    ``file_lengths`` maps repo key -> {path: line count}, used to check citation validity.
    """
    answerable = [r for r in records if r.answerable]
    out: dict[str, Any] = {"n": len(records), "n_answerable": len(answerable)}

    def spans(xs: list[str]) -> list[Span]:
        return [Span.parse(x) for x in xs]

    per_q = [(spans(r.retrieved), spans(r.gold), r.type) for r in answerable]
    out["retrieval"] = {
        "recall@5": _mean(recall_at_k(ret, g, 5) for ret, g, _ in per_q),
        "recall@10": _mean(recall_at_k(ret, g, 10) for ret, g, _ in per_q),
        "file_recall@10": _mean(recall_at_k(ret, g, 10, "file") for ret, g, _ in per_q),
        "mrr": _mean(reciprocal_rank(ret, g) for ret, g, _ in per_q),
        "ndcg@10": _mean(ndcg_at_k(ret, g, 10) for ret, g, _ in per_q),
    }
    by_type: dict[str, list[float]] = defaultdict(list)
    for ret, g, t in per_q:
        by_type[t].append(recall_at_k(ret, g, 10))
    out["retrieval"]["recall@10_by_type"] = {t: _mean(v) for t, v in sorted(by_type.items())}
    retrieve_s = [r.timings["retrieve_s"] for r in records if "retrieve_s" in r.timings]
    if retrieve_s:
        out["retrieval"]["latency_p50_s"] = round(percentile(retrieve_s, 50), 3)

    with_context = [r for r in answerable if r.context]
    if with_context:
        ctx_recall = [
            (recall_at_k(spans(r.context), spans(r.gold), len(r.context)), r.type)
            for r in with_context
        ]
        by_type_ctx: dict[str, list[float]] = defaultdict(list)
        for value, t in ctx_recall:
            by_type_ctx[t].append(value)
        out["context"] = {
            "recall": _mean(v for v, _ in ctx_recall),
            "recall_by_type": {t: _mean(v) for t, v in sorted(by_type_ctx.items())},
            "mean_chunks": _mean(len(r.context) for r in with_context),
            "mean_lines": _mean(
                sum(s.end - s.start + 1 for s in spans(r.context)) for r in with_context
            ),
        }

    generated = [r for r in records if r.answer is not None]
    if not generated:
        return out

    all_cites = [(r.repo, c) for r in generated for c in spans(r.citations)]
    valid = sum(
        c.path in file_lengths[repo] and c.end <= file_lengths[repo][c.path]
        for repo, c in all_cites
    )
    answered = [r for r in generated if r.answerable and not r.abstained]
    with_cites = [r for r in answered if r.citations]
    abst = abstention_scores(
        [bool(r.abstained) for r in generated], [r.answerable for r in generated]
    )
    totals = [r.timings["total_s"] for r in generated if "total_s" in r.timings]
    out["generation"] = {
        "n_citations": len(all_cites),
        "citation_validity": round(valid / len(all_cites), 4) if all_cites else None,
        "citation_precision": _mean(
            citation_precision(spans(r.citations), spans(r.gold)) or 0.0 for r in with_cites
        ),
        "citation_recall": _mean(
            citation_recall(spans(r.citations), spans(r.gold)) for r in answered
        ),
        "cited_answer_rate": round(len(with_cites) / len(answered), 4) if answered else None,
        "abstention": {k: round(v, 4) for k, v in asdict(abst).items()},
        "latency_p50_s": round(percentile(totals, 50), 2) if totals else None,
        "latency_p95_s": round(percentile(totals, 95), 2) if totals else None,
        "gated": sum(r.gated for r in generated),
    }
    structured = [r for r in generated if r.claims or r.parse_error]
    if structured:
        claims = [c for r in structured for c in r.claims]
        answered_any = [r for r in generated if not r.abstained]
        out["generation"]["verifier"] = {
            "n_claims": len(claims),
            "unverified_claim_rate": (
                round(sum(not c["verified"] for c in claims) / len(claims), 4) if claims else None
            ),
            "invalid_block_refs": sum(len(c["invalid_refs"]) for c in claims),
            "answers_with_unknown_identifier": (
                round(sum(bool(r.unknown_identifiers) for r in answered_any) / len(answered_any), 4)
                if answered_any
                else None
            ),
            "parse_errors": sum(r.parse_error for r in generated),
        }
    return out


RETRIEVAL_METRICS = ("recall@5", "recall@10", "mrr", "ndcg@10", "context_recall")


def per_question_retrieval(record: dict[str, Any], metric: str) -> float:
    """One retrieval metric for one stored (answerable) record, for significance tests."""
    ret = [Span.parse(x) for x in record["retrieved"]]
    gold = [Span.parse(x) for x in record["gold"]]
    if metric == "recall@5":
        return recall_at_k(ret, gold, 5)
    if metric == "recall@10":
        return recall_at_k(ret, gold, 10)
    if metric == "mrr":
        return reciprocal_rank(ret, gold)
    if metric == "ndcg@10":
        return ndcg_at_k(ret, gold, 10)
    if metric == "context_recall":
        context = [Span.parse(x) for x in record.get("context") or record["retrieved"][:5]]
        return recall_at_k(context, gold, len(context))
    raise ValueError(f"unknown metric {metric!r}")


def dataset_hash(eval_dir: Path) -> str:
    h = hashlib.sha256((eval_dir / "repos.yaml").read_bytes())
    for f in sorted((eval_dir / "datasets").glob("*.yaml")):
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def git_revision() -> str:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, check=False
        ).stdout.strip()

    rev = git("rev-parse", "--short", "HEAD") or "unknown"
    return rev + ("-dirty" if git("status", "--porcelain", "--untracked-files=no") else "")


def run(
    questions: Sequence[Question],
    pipelines: dict[str, tuple[Pipeline, Path]],
    *,
    generate: bool,
    progress: Callable[[int, int, Record], None] | None = None,
) -> list[Record]:
    """Evaluate each question with its repo's (pipeline, checkout root)."""
    records: list[Record] = []
    for i, q in enumerate(questions, 1):
        pipeline, root = pipelines[q.repo]
        rec = evaluate_question(q, root, pipeline, generate=generate)
        records.append(rec)
        if progress:
            progress(i, len(questions), rec)
    return records


def result_document(
    config: dict[str, Any],
    split: str,
    eval_dir: Path,
    records: list[Record],
    metrics: dict[str, Any],
) -> dict[str, Any]:
    return {
        "config": config,
        "split": split,
        "dataset_hash": dataset_hash(eval_dir),
        "git": git_revision(),
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "metrics": metrics,
        "records": [asdict(r) for r in records],
    }


@dataclass(frozen=True, slots=True)
class GateChoice:
    threshold: float
    false_abstain_rate: float  # answerable questions the gate would refuse
    unanswerable_caught: float  # unanswerable questions the gate would refuse
    n_answerable: int
    n_unanswerable: int


def tune_gate(
    records: Sequence[dict[str, Any]], signal: str = "dense_top", max_false_abstain: float = 0.05
) -> GateChoice:
    """Highest threshold whose false-abstain rate on these (dev) records stays within budget.

    Rule: refuse when the signal is below the threshold. Raising the threshold catches more
    unanswerable questions but refuses more answerable ones; the budget fixes that trade-off
    up front instead of picking whatever looks best on the test set.
    """
    pos = sorted(r["signals"][signal] for r in records if r["answerable"])
    neg = [r["signals"][signal] for r in records if not r["answerable"]]
    if not pos:
        raise ValueError("need answerable records with signals")
    allowed = int(max_false_abstain * len(pos))  # answerable questions we may refuse
    threshold = pos[allowed]  # refusing below this refuses exactly `allowed` of them
    return GateChoice(
        threshold=threshold,
        false_abstain_rate=sum(v < threshold for v in pos) / len(pos),
        unanswerable_caught=sum(v < threshold for v in neg) / len(neg) if neg else 0.0,
        n_answerable=len(pos),
        n_unanswerable=len(neg),
    )
