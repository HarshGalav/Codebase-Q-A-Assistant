"""CLI tests. They run offline: a pre-seeded checkout cache means fetch never hits the network."""

import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from codeqa.cli import app

FIXTURE = Path(__file__).parents[1] / "fixtures" / "sample_repo"
SHA = "a" * 40
runner = CliRunner()


def _question(qid: str, symbol: str) -> dict[str, Any]:
    return {
        "id": qid,
        "repo": "sample",
        "type": "lookup",
        "question": "Where are passwords hashed?",
        "gold": [{"path": "src/auth.py", "symbol": symbol}],
        "key_facts": ["sha256"],
    }


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    shutil.copytree(FIXTURE, tmp_path / "data" / "repos" / "o__sample" / SHA)
    monkeypatch.setenv("CODEQA_DATA_DIR", str(tmp_path / "data"))
    eval_dir = tmp_path / "eval"
    (eval_dir / "datasets").mkdir(parents=True)
    repos = {"sample": {"github": "o/sample", "tag": "v1", "sha": SHA, "language": "python"}}
    (eval_dir / "repos.yaml").write_text(yaml.safe_dump(repos))
    questions = [_question("s-001", "SessionManager.hash_password")]
    (eval_dir / "datasets" / "sample.yaml").write_text(yaml.safe_dump(questions))
    return tmp_path


def test_stats(workspace: Path) -> None:
    result = runner.invoke(app, ["eval", "stats", "--eval-dir", str(workspace / "eval")])
    assert result.exit_code == 0, result.output
    assert "sample" in result.output and "ALL" in result.output


def test_validate_ok_and_failing(workspace: Path) -> None:
    eval_dir = workspace / "eval"
    ok = runner.invoke(app, ["eval", "validate", "--eval-dir", str(eval_dir)])
    assert ok.exit_code == 0, ok.output
    assert "1 questions, 0 gold errors" in ok.output

    broken = [_question("s-001", "SessionManager.nope")]
    (eval_dir / "datasets" / "sample.yaml").write_text(yaml.safe_dump(broken))
    bad = runner.invoke(app, ["eval", "validate", "--eval-dir", str(eval_dir)])
    assert bad.exit_code == 1
    assert "s-001" in bad.output and "not found" in bad.output


def test_invalid_dataset_is_a_clean_error(workspace: Path) -> None:
    eval_dir = workspace / "eval"
    (eval_dir / "datasets" / "sample.yaml").write_text("- id: [unclosed\n")
    result = runner.invoke(app, ["eval", "stats", "--eval-dir", str(eval_dir)])
    assert result.exit_code == 2
    assert "invalid dataset" in result.output


def test_review_sheet(workspace: Path) -> None:
    out = workspace / "review"
    result = runner.invoke(
        app, ["eval", "review", "sample", "--eval-dir", str(workspace / "eval"), "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    sheet = (out / "sample.md").read_text()
    assert "s-001" in sheet and "def hash_password" in sheet and "src/auth.py:18-20" in sheet


def test_scan_uses_cached_checkout(workspace: Path) -> None:
    result = runner.invoke(app, ["scan", f"o/sample@{SHA}"])
    assert result.exit_code == 0, result.output
    assert "indexable files: 4" in result.output
