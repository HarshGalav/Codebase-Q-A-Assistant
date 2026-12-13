"""Command-line entry point: ``uv run codeqa --help``."""

from __future__ import annotations

import json
import logging
from collections import Counter
from functools import cache
from pathlib import Path
from typing import Literal

import typer

from codeqa.config import get_settings
from codeqa.eval import report, runner
from codeqa.eval.dataset import Dataset, PinnedRepo
from codeqa.eval.dataset import load_dataset as _load_dataset
from codeqa.eval.gold import GoldError, resolve_question
from codeqa.eval.metrics import paired_bootstrap
from codeqa.index.embedder import Embedder, FastEmbedEmbedder, OllamaEmbedder
from codeqa.index.repo_index import RepoIndex, load_or_build
from codeqa.ingest.fetch import Checkout, RepoRef, fetch_repo
from codeqa.ingest.files import scan_repo
from codeqa.llm import OllamaLLM
from codeqa.pipeline import Pipeline
from codeqa.pipeline_config import EmbedderConfig, PipelineConfig
from codeqa.rerank import FastEmbedReranker, Reranker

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


@cache
def _embedder(cfg: EmbedderConfig) -> Embedder:
    settings = get_settings()
    if cfg.provider == "ollama":
        return OllamaEmbedder(
            cfg.model,
            base_url=settings.ollama_url,
            batch_size=cfg.batch_size,
            document_prefix=cfg.document_prefix,
            query_prefix=cfg.query_prefix,
        )
    return FastEmbedEmbedder(cfg.model, cache_dir=settings.models_dir, batch_size=cfg.batch_size)


@cache
def _reranker(model: str, batch_size: int) -> Reranker:
    return FastEmbedReranker(model, cache_dir=get_settings().models_dir, batch_size=batch_size)


def _pipeline(
    config: PipelineConfig, index: RepoIndex, *, generate: bool, repo_name: str
) -> Pipeline:
    """Build a pipeline with exactly the components the config switches on."""
    rr = config.retrieval.rerank
    needs_llm = generate or config.retrieval.query_expansion is not None
    return Pipeline(
        config,
        index,
        _embedder(config.embedder),
        OllamaLLM(get_settings().ollama_url) if needs_llm else None,
        reranker=_reranker(rr.model, rr.batch_size) if rr else None,
        repo_name=repo_name,
    )


def _index(checkout: Checkout, config: PipelineConfig) -> RepoIndex:
    settings = get_settings()
    cache_dir = settings.index_dir / checkout.repo.slug / checkout.sha
    return load_or_build(
        checkout.path,
        cache_dir,
        config,
        lambda: _embedder(config.embedder),
    )


@app.command()
def ask(repo: str, question: str, config_path: Path = CONFIG) -> None:
    """Index REPO (cached) and answer QUESTION with citations."""
    config = PipelineConfig.load(config_path)
    checkout = fetch_repo(RepoRef.parse(repo), get_settings().repos_dir)
    index = _index(checkout, config)
    pipeline = _pipeline(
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
        index = _index(checkout, config)
        typer.echo(f" {len(index.chunks)} chunks")
        pinned = dataset.repos[key]
        pipeline = _pipeline(config, index, generate=not retrieval_only, repo_name=pinned.github)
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


@eval_app.command("report")
def eval_report(
    results_dir: Path = typer.Option(Path("eval/results")),
    results_md: Path = typer.Option(Path("eval/RESULTS.md")),
) -> None:
    """Regenerate the ablation tables in RESULTS.md from saved runs (smoke runs excluded)."""
    runs = report.load_runs(results_dir)
    report.update_results_md(results_md, runs)
    typer.echo(f"updated {results_md} from {len(runs)} runs")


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
