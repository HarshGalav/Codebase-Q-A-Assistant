"""Checks on the real eval dataset in eval/ (not a fixture)."""

from pathlib import Path

import pytest

from codeqa.config import get_settings
from codeqa.eval.dataset import QuestionType, load_dataset
from codeqa.eval.gold import resolve_question

EVAL_DIR = Path(__file__).parents[2] / "eval"


def test_dataset_schema_and_balance() -> None:
    ds = load_dataset(EVAL_DIR)
    assert set(ds.repos) == {"flask", "httpx", "express"}
    stats = ds.stats()
    for repo, row in stats.items():
        assert row["total"] >= 30, repo
        assert row[QuestionType.UNANSWERABLE.value] / row["total"] >= 0.15, repo
        assert row["dev"] > 0 and row["test"] > row["dev"], repo


@pytest.mark.network
def test_gold_resolves_against_pinned_commits() -> None:
    """Needs the pinned checkouts (run `make eval-fetch` once); skipped when absent."""
    ds = load_dataset(EVAL_DIR)
    repos_dir = get_settings().repos_dir
    if not repos_dir.is_absolute():
        repos_dir = EVAL_DIR.parent / repos_dir
    for q in ds.questions:
        pinned = ds.repos[q.repo]
        root = repos_dir / pinned.github.replace("/", "__") / pinned.sha
        if not root.is_dir():
            pytest.skip(f"checkout missing: {root}")
        resolve_question(q, root)  # raises GoldError on any mismatch
