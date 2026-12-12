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
    answer: str | None = None
    citations: list[str] = field(default_factory=list)
    abstained: bool | None = None
    timings: dict[str, float] = field(default_factory=dict)


def evaluate_question(
    q: Question, repo_root: Path, pipeline: Pipeline, *, generate: bool
) -> Record:
    gold = resolve_question(q, repo_root).spans if q.answerable else []
    answer = pipeline.answer(q.question) if generate else None
    hits = answer.hits if answer else pipeline.retrieve(q.question)
    record = Record(
        id=q.id,
        repo=q.repo,
        type=q.type.value,
        answerable=q.answerable,
        gold=[str(g) for g in gold],
        retrieved=[str(h.chunk.span) for h in hits],
        scores=[round(h.score, 4) for h in hits],
    )
    if answer:
        record.answer = answer.text
        record.citations = [str(c) for c in answer.citations]
        record.abstained = answer.abstained
        record.timings = {k: round(v, 3) for k, v in answer.timings.items()}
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
    }
    return out


RETRIEVAL_METRICS = ("recall@5", "recall@10", "mrr", "ndcg@10")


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
