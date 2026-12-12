from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from codeqa.eval.dataset import Dataset, GoldRef, Question, QuestionType, load_dataset
from codeqa.eval.gold import GoldError, resolve_question, resolve_ref
from codeqa.spans import Span

FIXTURE = Path(__file__).parents[1] / "fixtures" / "sample_repo"
REPO = {"github": "o/r", "tag": "v1", "sha": "a" * 40, "language": "python"}


def q(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "r-001",
        "repo": "r",
        "type": "lookup",
        "question": "Where are passwords hashed?",
        "gold": [{"path": "src/auth.py", "symbol": "SessionManager.hash_password"}],
        "key_facts": ["sha256"],
    }
    return base | overrides


class TestSchema:
    def test_valid(self) -> None:
        question = Question.model_validate(q())
        assert question.answerable and question.type is QuestionType.LOOKUP

    def test_unanswerable(self) -> None:
        question = Question.model_validate(q(type="unanswerable", gold=[], key_facts=[]))
        assert not question.answerable

    @pytest.mark.parametrize(
        "overrides",
        [
            {"gold": []},  # answerable without gold
            {"key_facts": []},  # answerable without facts
            {"type": "unanswerable"},  # unanswerable with gold
            {"type": "multi_hop"},  # multi-hop with one gold ref
            {"question": "short"},
            {"extra_field": 1},
        ],
    )
    def test_rejects(self, overrides: dict[str, Any]) -> None:
        with pytest.raises(ValidationError):
            Question.model_validate(q(**overrides))

    @pytest.mark.parametrize(
        "ref",
        [
            {"path": "a.py"},
            {"path": "a.py", "symbol": "f", "lines": [1, 2]},
            {"path": "a.py", "lines": [5, 2]},
        ],
    )
    def test_gold_ref_needs_one_locator(self, ref: dict[str, Any]) -> None:
        with pytest.raises(ValidationError):
            GoldRef.model_validate(ref)

    def test_duplicate_ids_and_unknown_repo(self) -> None:
        with pytest.raises(ValidationError, match="duplicate"):
            Dataset.model_validate({"repos": {"r": REPO}, "questions": [q(), q()]})
        with pytest.raises(ValidationError, match="unknown repos"):
            Dataset.model_validate({"repos": {"r": REPO}, "questions": [q(repo="zzz")]})


class TestSplit:
    def _dataset(self, n: int) -> Dataset:
        qs = [q(id=f"r-{i:03}") for i in range(n)]
        qs += [q(id=f"u-{i:03}", type="unanswerable", gold=[], key_facts=[]) for i in range(n)]
        return Dataset.model_validate({"repos": {"r": REPO}, "questions": qs})

    def test_partition_is_stratified_and_deterministic(self) -> None:
        ds = self._dataset(10)
        dev, test = ds.split("dev"), ds.split("test")
        assert len(dev) + len(test) == len(ds.split("all")) == 20
        assert not {x.id for x in dev} & {x.id for x in test}
        assert sum(x.answerable for x in dev) == 4  # 40% of each (repo, type) group
        assert sum(not x.answerable for x in dev) == 4
        assert [x.id for x in dev] == [x.id for x in self._dataset(10).split("dev")]

    def test_stats(self) -> None:
        stats = self._dataset(5).stats()
        assert stats["r"]["lookup"] == 5 and stats["r"]["unanswerable"] == 5
        assert stats["r"]["dev"] + stats["r"]["test"] == stats["r"]["total"] == 10


def test_load_dataset(tmp_path: Path) -> None:
    (tmp_path / "datasets").mkdir()
    (tmp_path / "repos.yaml").write_text(yaml.safe_dump({"r": REPO}))
    (tmp_path / "datasets" / "r.yaml").write_text(yaml.safe_dump([q()]))
    (tmp_path / "datasets" / "empty.yaml").write_text("")
    ds = load_dataset(tmp_path)
    assert [x.id for x in ds.questions] == ["r-001"]


class TestGoldResolution:
    @pytest.mark.parametrize(
        ("path", "symbol", "lines"),
        [
            ("src/auth.py", "SESSION_TTL", (5, 5)),
            ("src/auth.py", "AuthError", (8, 9)),
            ("src/auth.py", "SessionManager.hash_password", (18, 20)),  # includes decorator
            ("src/auth.py", "SessionManager.Token.refresh", (28, 29)),
            ("src/auth.py", "require_login", (32, 36)),
            ("web/server.js", "createServer", (5, 7)),
            ("web/server.js", "res.json", (12, 15)),
            ("web/server.js", "Router.handle", (22, 24)),
            ("web/server.js", "retry", (27, 31)),
            ("web/payments.ts", "Payment", (1, 4)),
            ("web/payments.ts", "charge", (8, 13)),
        ],
    )
    def test_symbols(self, path: str, symbol: str, lines: tuple[int, int]) -> None:
        span = resolve_ref(GoldRef(path=path, symbol=symbol), FIXTURE)
        assert span == Span(path, *lines)

    def test_explicit_lines(self) -> None:
        assert resolve_ref(GoldRef(path="README.md", lines=(1, 3)), FIXTURE) == Span(
            "README.md", 1, 3
        )

    @pytest.mark.parametrize(
        ("ref", "match"),
        [
            (GoldRef(path="nope.py", symbol="f"), "file not found"),
            (GoldRef(path="src/auth.py", symbol="SessionManager.nope"), "not found"),
            (GoldRef(path="src/auth.py", symbol="wrapper"), "not found"),  # nested, not top-level
            (GoldRef(path="README.md", symbol="x"), "unsupported"),
            (GoldRef(path="README.md", lines=(1, 99)), "exceed"),
        ],
    )
    def test_errors(self, ref: GoldRef, match: str) -> None:
        with pytest.raises(GoldError, match=match):
            resolve_ref(ref, FIXTURE)

    def test_resolve_question(self) -> None:
        resolved = resolve_question(Question.model_validate(q()), FIXTURE)
        assert resolved.spans == [Span("src/auth.py", 18, 20)]
