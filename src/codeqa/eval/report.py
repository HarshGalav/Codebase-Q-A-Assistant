"""Regenerate the ablation tables in RESULTS.md from the saved run files in eval/results/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

START, END = "<!-- results:start -->", "<!-- results:end -->"

COLUMNS: list[tuple[str, tuple[str, ...], str]] = [
    ("lines/chunk", ("index", "mean_lines"), "raw"),
    ("R@5", ("retrieval", "recall@5"), "pct"),
    ("R@10", ("retrieval", "recall@10"), "pct"),
    ("file R@10", ("retrieval", "file_recall@10"), "pct"),
    ("MRR", ("retrieval", "mrr"), "dec"),
    ("nDCG@10", ("retrieval", "ndcg@10"), "dec"),
    ("ctx recall", ("context", "recall"), "pct"),
    ("ctx lines", ("context", "mean_lines"), "int"),
    ("retr. s", ("retrieval", "latency_p50_s"), "raw"),
    ("cited ans.", ("generation", "cited_answer_rate"), "pct"),
    ("# cit.", ("generation", "n_citations"), "raw"),
    ("cit. valid", ("generation", "citation_validity"), "pct"),
    ("cit. prec.", ("generation", "citation_precision"), "pct"),
    ("cit. recall", ("generation", "citation_recall"), "pct"),
    ("unverified claims", ("generation", "verifier", "unverified_claim_rate"), "pct"),
    ("fact recall", ("judge", "key_fact_recall"), "pct"),
    ("faithful", ("judge", "faithfulness"), "pct"),
    ("abstain F1", ("generation", "abstention", "f1"), "dec"),
    ("false abstain", ("generation", "abstention", "false_abstain_rate"), "pct"),
    ("p50 s", ("generation", "latency_p50_s"), "raw"),
]


def _get(metrics: dict[str, Any], path: tuple[str, ...]) -> Any:
    node: Any = metrics
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def _fmt(value: Any, kind: str) -> str:
    if value is None:
        return "-"
    if kind == "pct":
        return f"{100 * value:.1f}%"
    if kind == "dec":
        return f"{value:.3f}"
    if kind == "int":
        return str(round(value))
    return str(value)


def load_runs(results_dir: Path) -> list[dict[str, Any]]:
    """All saved runs, oldest first. Smoke runs (``--limit``) are excluded."""
    files = [p for p in sorted(results_dir.glob("*.json")) if "-limit" not in p.stem]
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    return sorted(runs, key=lambda r: r["created"])


def render_tables(runs: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for split in ("test", "dev"):
        rows = [r for r in runs if r["split"] == split]
        if not rows:
            continue
        header = ["config", "n", *[c[0] for c in COLUMNS]]
        parts.append(f"### {split} split\n")
        parts.append("| " + " | ".join(header) + " |")
        parts.append("|" + "---|" + "---:|" * (len(header) - 1))
        for r in rows:
            m = r["metrics"]
            cells = [f"`{r['config']['name']}`", str(m["n"])]
            cells += [_fmt(_get(m, path), kind) for _, path, kind in COLUMNS]
            parts.append("| " + " | ".join(cells) + " |")
        parts.append("")
    if not parts:
        return "_No runs yet._\n"
    parts.append(
        "Retrieval columns use answerable questions only. `ctx recall` = share of gold spans "
        "covered by the chunks given to the LLM (top hits plus any expanded definitions); "
        "`ctx lines` = mean lines of code in that context; `retr. s` = median time from "
        "question to context (embedding, search, reranking, expansion). "
        "`cited ans.` = share of non-abstained answers to answerable questions that cite "
        "at least one file+line span; `# cit.` = total "
        "citations parsed (read the citation columns with that sample size in mind). "
        "`cit. valid` = share of cited "
        "spans that exist in the repo (1 minus the hallucinated-citation rate). "
        "`unverified claims` = grounded-mode claims the verifier could not tie to a valid "
        "citation or that name an identifier absent from the repo. `fact recall` = share of "
        "reference key facts the answer conveys (LLM judge; refusing an answerable question "
        "scores 0); `faithful` = share of cited claims the judge finds supported by the cited "
        "code. "
        "`p50 s` is end-to-end per question including generation; all timings on an "
        "M1 / 8 GB laptop."
    )
    return "\n".join(parts) + "\n"


def update_results_md(results_md: Path, runs: list[dict[str, Any]]) -> None:
    text = results_md.read_text(encoding="utf-8")
    block = f"{START}\n{render_tables(runs)}{END}"
    if START in text and END in text:
        before, rest = text.split(START, 1)
        _, after = rest.split(END, 1)
        text = before + block + after
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    results_md.write_text(text, encoding="utf-8")
