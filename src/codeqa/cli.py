"""Command-line entry point: ``uv run codeqa --help``."""

from __future__ import annotations

import json
import logging
import random
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import typer
import yaml

from codeqa import components
from codeqa.config import get_settings
from codeqa.eval import chart, report, runner
from codeqa.eval.dataset import Dataset, PinnedRepo
from codeqa.eval.dataset import load_dataset as _load_dataset
from codeqa.eval.gold import GoldError, resolve_question
from codeqa.eval.judge import CachedJudge, JudgeInputs, answer_text, judge_record, summarize
from codeqa.eval.metrics import cohen_kappa, paired_bootstrap
from codeqa.ingest.fetch import Checkout, RepoRef, fetch_repo
from codeqa.ingest.files import read_text, scan_repo
from codeqa.llm import OllamaLLM
from codeqa.pipeline import Pipeline
from codeqa.pipeline_config import PipelineConfig
from codeqa.spans import Span

app = typer.Typer(no_args_is_help=True, add_completion=False)
eval_app = typer.Typer(no_args_is_help=True, help="Evaluation dataset tools.")
app.add_typer(eval_app, name="eval")

EVAL_DIR = typer.Option(Path("eval"), help="Directory holding repos.yaml and datasets/.")
CONFIG = typer.Option(
    Path("configs/phase1_baseline.yaml"), "--config", "-c", help="Pipeline config YAML."
)


@app.callback()
def _main(verbose: bool = typer.Option(False, "--verbose", "-v")) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per request is noise


@app.command()
def ask(repo: str, question: str, config_path: Path = CONFIG) -> None:
    """Index REPO (cached) and answer QUESTION with citations."""
    config = PipelineConfig.load(config_path)
    checkout = fetch_repo(RepoRef.parse(repo), get_settings().repos_dir)
    index = components.open_index(checkout, config)
    pipeline = components.pipeline(
        config, index, generate=True, repo_name=f"{checkout.repo.owner}/{checkout.repo.name}"
    )
    answer = pipeline.answer(question)
    typer.echo(answer.text)
    typer.secho("\ncontext given to the model:", bold=True)
    n_top = len(answer.context) - answer.n_expanded
    for i, chunk in enumerate(answer.context):
        typer.echo(f"  {'' if i < n_top else '+ called: '}{chunk.span}")
    typer.echo(f"\n{answer.timings['total_s']:.1f}s")


@app.command()
def scan(repo: str) -> None:
    """Fetch REPO (owner/name[@ref] or URL) and report what would be indexed."""
    settings = get_settings()
    checkout = fetch_repo(RepoRef.parse(repo), settings.repos_dir)
    result = scan_repo(checkout.path, max_file_bytes=settings.max_file_bytes)
    typer.echo(f"{checkout.repo} @ {checkout.sha[:12]} -> {checkout.path}")
    typer.echo(
        f"indexable files: {len(result.files)}  lines: {sum(f.num_lines for f in result.files):,}"
    )
    for lang, n in Counter(f.language for f in result.files).most_common():
        typer.echo(f"  {lang:<12} {n}")
    typer.echo(f"skipped: {len(result.skipped)}")
    for reason, n in result.skip_summary().most_common():
        typer.echo(f"  {reason:<16} {n}")


def load_dataset(eval_dir: Path) -> Dataset:
    """Load the dataset, turning schema/YAML problems into a clean CLI error."""
    try:
        return _load_dataset(eval_dir)
    except ValueError as e:  # pydantic's ValidationError is a ValueError
        typer.secho(f"invalid dataset: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(2) from None


def _checkout(pinned: PinnedRepo) -> Checkout:
    return fetch_repo(RepoRef.parse(f"{pinned.github}@{pinned.sha}"), get_settings().repos_dir)


@eval_app.command("fetch")
def eval_fetch(eval_dir: Path = EVAL_DIR) -> None:
    """Fetch every pinned eval repository (cached by commit SHA)."""
    for key, pinned in load_dataset(eval_dir).repos.items():
        typer.echo(f"{key}: {pinned.github}@{pinned.tag} -> {_checkout(pinned).path}")


@eval_app.command("stats")
def eval_stats(eval_dir: Path = EVAL_DIR) -> None:
    """Question counts per repo, type and split."""
    stats = load_dataset(eval_dir).stats()
    cols = ["lookup", "conceptual", "multi_hop", "unanswerable", "dev", "test", "total"]
    typer.echo(f"{'repo':<10}" + "".join(f"{c:>14}" for c in cols))
    for repo, row in stats.items():
        typer.echo(f"{repo:<10}" + "".join(f"{row.get(c, 0):>14}" for c in cols))
    totals = {c: sum(r.get(c, 0) for r in stats.values()) for c in cols}
    typer.echo(f"{'ALL':<10}" + "".join(f"{totals[c]:>14}" for c in cols))


@eval_app.command("validate")
def eval_validate(eval_dir: Path = EVAL_DIR) -> None:
    """Check every gold reference resolves against its pinned commit."""
    dataset = load_dataset(eval_dir)
    errors = _gold_errors(dataset)
    for e in errors:
        typer.secho(e, fg=typer.colors.RED)
    typer.echo(f"{len(dataset.questions)} questions, {len(errors)} gold errors")
    raise typer.Exit(1 if errors else 0)


@eval_app.command("review")
def eval_review(
    repo: str = typer.Argument(..., help="Repo key from repos.yaml"),
    eval_dir: Path = EVAL_DIR,
    out: Path = typer.Option(Path("data/review"), help="Output directory"),
) -> None:
    """Write a Markdown sheet showing each question next to its gold code, for human review."""
    dataset = load_dataset(eval_dir)
    pinned = dataset.repos[repo]
    root = _checkout(pinned).path
    parts = [f"# Review sheet: {repo} ({pinned.github}@{pinned.tag})\n"]
    for q in (q for q in dataset.questions if q.repo == repo):
        parts.append(f"## {q.id} · {q.type.value}\n\n**Q:** {q.question}\n")
        parts.extend(f"- fact: {f}" for f in q.key_facts)
        if q.notes:
            parts.append(f"\n_notes: {q.notes}_")
        for span in resolve_question(q, root).spans:
            lines = (root / span.path).read_text(encoding="utf-8").splitlines()
            snippet = "\n".join(lines[span.start - 1 : min(span.end, span.start + 59)])
            more = "\n# … truncated" if span.end - span.start >= 60 else ""
            parts.append(f"\n`{span}`\n\n```\n{snippet}{more}\n```")
        parts.append("\n---\n")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{repo}.md"
    path.write_text("\n".join(parts), encoding="utf-8")
    typer.echo(f"wrote {path}")


@eval_app.command("run")
def eval_run(
    config_path: Path = CONFIG,
    split: str = typer.Option("dev", help="dev, test or all"),
    retrieval_only: bool = typer.Option(False, help="Skip the LLM; score retrieval only."),
    limit: int = typer.Option(0, help="Only the first N questions (smoke test)."),
    eval_dir: Path = EVAL_DIR,
    out_dir: Path = typer.Option(Path("eval/results"), help="Where run files are written."),
) -> None:
    """Run a pipeline config over the eval set and write a scored run file."""
    if split not in ("dev", "test", "all"):
        raise typer.BadParameter("split must be dev, test or all")
    split_name: Literal["dev", "test", "all"] = split  # type: ignore[assignment]
    config = PipelineConfig.load(config_path)
    dataset = load_dataset(eval_dir)
    questions = dataset.split(split_name)[: limit or None]

    pipelines: dict[str, tuple[Pipeline, Path]] = {}
    file_lengths: dict[str, dict[str, int]] = {}
    index_stats: dict[str, dict[str, float]] = {}
    for key in sorted({q.repo for q in questions}):
        checkout = _checkout(dataset.repos[key])
        typer.echo(f"index {key} ...", nl=False)
        index = components.open_index(checkout, config)
        typer.echo(f" {len(index.chunks)} chunks")
        pinned = dataset.repos[key]
        pipeline = components.pipeline(
            config, index, generate=not retrieval_only, repo_name=pinned.github
        )
        pipelines[key] = (pipeline, checkout.path)
        file_lengths[key] = index.file_lengths
        sizes = [c.span.end - c.span.start + 1 for c in index.chunks]
        index_stats[key] = {"chunks": len(sizes), "mean_lines": round(sum(sizes) / len(sizes), 1)}

    def progress(i: int, n: int, rec: runner.Record) -> None:
        extra = (
            ""
            if rec.answer is None
            else f"  cites={len(rec.citations)}" + ("  ABSTAIN" if rec.abstained else "")
        )
        typer.echo(f"[{i:>3}/{n}] {rec.id}{extra}")

    records = runner.run(questions, pipelines, generate=not retrieval_only, progress=progress)
    metrics = runner.aggregate(records, file_lengths)
    metrics["index"] = {
        "per_repo": index_stats,
        "mean_lines": round(
            sum(v["mean_lines"] * v["chunks"] for v in index_stats.values())
            / max(1, sum(v["chunks"] for v in index_stats.values())),
            1,
        ),
    }
    name = config.name + ("-retrieval" if retrieval_only else "")
    doc = runner.result_document(
        {**config.model_dump(), "name": name}, split, eval_dir, records, metrics
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"-limit{limit}" if limit else ""
    path = out_dir / f"{name}__{split}{suffix}.json"
    path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    typer.echo(json.dumps(metrics, indent=2))
    typer.echo(f"wrote {path}")


@eval_app.command("compare")
def eval_compare(run_a: Path, run_b: Path) -> None:
    """Paired bootstrap of retrieval metrics: is RUN_B really better than RUN_A?"""
    a_doc, b_doc = (json.loads(p.read_text(encoding="utf-8")) for p in (run_a, run_b))
    a_recs = {r["id"]: r for r in a_doc["records"] if r["answerable"]}
    b_recs = {r["id"]: r for r in b_doc["records"] if r["answerable"]}
    ids = sorted(a_recs.keys() & b_recs.keys())
    if not ids:
        raise typer.BadParameter("the two runs share no answerable questions")
    typer.echo(f"{a_doc['config']['name']} -> {b_doc['config']['name']}  ({len(ids)} questions)")
    for metric in runner.RETRIEVAL_METRICS:
        a = [runner.per_question_retrieval(a_recs[i], metric) for i in ids]
        b = [runner.per_question_retrieval(b_recs[i], metric) for i in ids]
        r = paired_bootstrap(a, b)
        typer.echo(
            f"  {metric:<14} {r.mean_a:.3f} -> {r.mean_b:.3f}  diff {r.diff:+.3f}  "
            f"95% CI [{r.ci_low:+.3f}, {r.ci_high:+.3f}]  p={r.p_value:.3f}"
        )


@eval_app.command("tune-gate")
def eval_tune_gate(
    run_file: Path,
    max_false_abstain: float = typer.Option(0.05, help="Budget of answerable questions refused."),
    signal: str = typer.Option("dense_top", help="Retrieval signal the gate thresholds."),
) -> None:
    """Pick the abstain-gate threshold from a DEV run (never tune on test)."""
    doc = json.loads(run_file.read_text(encoding="utf-8"))
    if doc.get("split") == "test":
        raise typer.BadParameter("tune on the dev split; test is for reporting")
    choice = runner.tune_gate(doc["records"], signal, max_false_abstain)
    typer.echo(
        f"abstain_below: {choice.threshold:.4f}  ({signal}; on {choice.n_answerable} answerable / "
        f"{choice.n_unanswerable} unanswerable dev questions: refuses "
        f"{choice.false_abstain_rate:.1%} of answerable, catches "
        f"{choice.unanswerable_caught:.1%} of unanswerable)"
    )


def _span_reader(root: Path) -> Callable[[str], str]:
    lines_cache: dict[str, list[str]] = {}

    def read(span_text: str) -> str:
        span = Span.parse(span_text)
        if span.path not in lines_cache:
            lines_cache[span.path] = read_text(root, span.path).splitlines()
        return "\n".join(lines_cache[span.path][span.start - 1 : span.end])

    return read


@eval_app.command("judge")
def eval_judge(
    run_files: list[Path],
    model: str = typer.Option("phi3", help="Ollama model used as the judge."),
    eval_dir: Path = EVAL_DIR,
) -> None:
    """Add LLM-judge verdicts (key facts, faithfulness) to saved runs, in place."""
    dataset = load_dataset(eval_dir)
    questions = {q.id: q for q in dataset.questions}
    settings = get_settings()
    judge = CachedJudge(
        OllamaLLM(settings.ollama_url, num_thread=settings.ollama_num_thread),
        model,
        settings.data_dir / "judge_cache" / f"{model}.jsonl",
    )
    readers = {key: _span_reader(_checkout(pinned).path) for key, pinned in dataset.repos.items()}
    for path in run_files:
        doc = json.loads(path.read_text(encoding="utf-8"))
        records = doc["records"]
        for i, r in enumerate(records, start=1):
            q = questions[r["id"]]
            r["judge"] = judge_record(
                r, JudgeInputs(q.question, q.key_facts), judge, readers[r["repo"]]
            )
            typer.echo(f"\r{path.stem}: {i}/{len(records)}", nl=False)
        doc["metrics"]["judge"] = summarize(records, model)
        path.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        typer.echo(f"\n{json.dumps(doc['metrics']['judge'])}")


@eval_app.command("label-sheet")
def eval_label_sheet(
    run_files: list[Path],
    n: int = typer.Option(30, help="How many (answer, fact) pairs to label."),
    seed: int = 0,
    out: Path = typer.Option(Path("eval/labels/key_facts.yaml"), help="Sheet to write."),
    eval_dir: Path = EVAL_DIR,
) -> None:
    """Sample judged (answer, fact) pairs for a human to label, blind to the judge."""
    items = []
    for path in run_files:
        doc = json.loads(path.read_text(encoding="utf-8"))
        for r in doc["records"]:
            facts = (r.get("judge") or {}).get("facts")
            for idx, verdict in enumerate(facts or []):
                if verdict is not None:
                    items.append((str(path), r, idx))
    if not items:
        raise typer.BadParameter("no judged facts in these runs: run `codeqa eval judge` first")
    random.Random(seed).shuffle(items)
    questions = {q.id: q for q in load_dataset(eval_dir).questions}
    sheet = [
        {
            "run": run,
            "id": r["id"],
            "fact_index": idx,
            "question": questions[r["id"]].question,
            "answer": answer_text(r),  # exactly what the judge saw
            "fact": questions[r["id"]].key_facts[idx],
            "label": None,  # fill in: true if the answer conveys the fact, else false
        }
        for run, r, idx in items[:n]
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# For each item set `label: true` if the answer states or clearly implies the fact,\n"
        "# otherwise `label: false`. Do not look up the judge's verdict. Then run:\n"
        f"#   uv run codeqa eval kappa {out}\n"
    )
    out.write_text(header + yaml.safe_dump(sheet, sort_keys=False, width=100), encoding="utf-8")
    typer.echo(f"wrote {len(sheet)} items to {out}")


@eval_app.command("kappa")
def eval_kappa(sheet: Path = typer.Argument(Path("eval/labels/key_facts.yaml"))) -> None:
    """Agreement between your labels and the judge (Cohen's kappa)."""
    items = yaml.safe_load(sheet.read_text(encoding="utf-8")) or []
    runs: dict[str, dict[str, Any]] = {}
    human, judge = [], []
    for item in items:
        if not isinstance(item.get("label"), bool):
            continue
        if item["run"] not in runs:
            doc = json.loads(Path(item["run"]).read_text(encoding="utf-8"))
            runs[item["run"]] = {r["id"]: r for r in doc["records"]}
        verdict = runs[item["run"]][item["id"]]["judge"]["facts"][item["fact_index"]]
        human.append(item["label"])
        judge.append(verdict)
    if len(human) < 2:
        raise typer.BadParameter(f"only {len(human)} labelled items in {sheet}")
    agree = sum(h == j for h, j in zip(human, judge, strict=True)) / len(human)
    kappa = cohen_kappa(human, judge)
    typer.echo(f"{len(human)} items: raw agreement {agree:.1%}, Cohen's kappa {kappa:.3f}")


@eval_app.command("report")
def eval_report(
    results_dir: Path = typer.Option(Path("eval/results")),
    results_md: Path = typer.Option(Path("eval/RESULTS.md")),
) -> None:
    """Regenerate the ablation tables in RESULTS.md from saved runs (smoke runs excluded)."""
    runs = report.load_runs(results_dir)
    report.update_results_md(results_md, runs)
    charts = chart.write_charts(runs, results_md.parent)
    typer.echo(f"updated {results_md} from {len(runs)} runs; charts: {[str(c) for c in charts]}")


def _gold_errors(dataset: Dataset) -> list[str]:
    errors: list[str] = []
    roots = {key: _checkout(p).path for key, p in dataset.repos.items()}
    for q in dataset.questions:
        try:
            resolve_question(q, roots[q.repo])
        except GoldError as e:
            errors.append(f"{q.id}: {e}")
    return errors


if __name__ == "__main__":
    app()
