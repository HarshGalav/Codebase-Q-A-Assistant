"""Command-line entry point: ``uv run codeqa --help``."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import typer

from codeqa.config import get_settings
from codeqa.eval.dataset import Dataset, PinnedRepo
from codeqa.eval.dataset import load_dataset as _load_dataset
from codeqa.eval.gold import GoldError, resolve_question
from codeqa.ingest.fetch import Checkout, RepoRef, fetch_repo
from codeqa.ingest.files import scan_repo

app = typer.Typer(no_args_is_help=True, add_completion=False)
eval_app = typer.Typer(no_args_is_help=True, help="Evaluation dataset tools.")
app.add_typer(eval_app, name="eval")

EVAL_DIR = typer.Option(Path("eval"), help="Directory holding repos.yaml and datasets/.")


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
