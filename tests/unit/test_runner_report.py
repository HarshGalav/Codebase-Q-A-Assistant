import json
from pathlib import Path

import pytest

from codeqa.eval.dataset import Question
from codeqa.eval.report import END, START, load_runs, render_tables, update_results_md
from codeqa.eval.runner import Record, aggregate, run
from codeqa.index.repo_index import build_index
from codeqa.pipeline import Pipeline
from codeqa.pipeline_config import PipelineConfig
from codeqa.spans import Span
from tests.fakes import FakeLLM, HashingEmbedder

FIXTURE = Path(__file__).parents[1] / "fixtures" / "sample_repo"
LENGTHS = {"r": {"a.py": 100, "b.py": 50}}


def rec(**kw: object) -> Record:
    base: dict[str, object] = {
        "id": "q",
        "repo": "r",
        "type": "lookup",
        "answerable": True,
        "gold": ["a.py:10-20"],
        "retrieved": [],
        "scores": [],
    }
    base.update(kw)
    return Record(**base)  # type: ignore[arg-type]


class TestAggregate:
    def test_retrieval_only(self) -> None:
        records = [
            rec(id="1", retrieved=["a.py:15-30", "b.py:1-5"]),  # hit at rank 1
            rec(id="2", retrieved=["b.py:1-5", "a.py:1-12"]),  # hit at rank 2
            rec(id="3", type="unanswerable", answerable=False, gold=[], retrieved=["b.py:1-2"]),
        ]
        m = aggregate(records, LENGTHS)
        assert m["n"] == 3 and m["n_answerable"] == 2
        assert m["retrieval"]["recall@10"] == 1.0
        assert m["retrieval"]["mrr"] == 0.75
        assert m["retrieval"]["recall@10_by_type"] == {"lookup": 1.0}
        assert "generation" not in m

    def test_generation_metrics(self) -> None:
        timings = {"total_s": 2.0}
        records = [
            # answered with one good + one hallucinated citation
            rec(
                id="1",
                answer="x",
                citations=["a.py:12-14", "ghost.py:1-2"],
                abstained=False,
                timings=timings,
            ),
            # answered, valid citation but wrong place
            rec(id="2", answer="x", citations=["b.py:1-3"], abstained=False, timings=timings),
            # answerable but the model refused -> false abstention
            rec(id="3", answer="NOT_FOUND", abstained=True, timings={"total_s": 4.0}),
            # unanswerable and correctly refused
            rec(
                id="4",
                type="unanswerable",
                answerable=False,
                gold=[],
                answer="NOT_FOUND",
                abstained=True,
                timings=timings,
            ),
        ]
        g = aggregate(records, LENGTHS)["generation"]
        assert g["n_citations"] == 3
        assert g["citation_validity"] == pytest.approx(2 / 3, abs=1e-4)
        assert g["citation_precision"] == pytest.approx((0.5 + 0.0) / 2)
        assert g["citation_recall"] == pytest.approx(0.5)  # only answered questions 1 and 2
        assert g["cited_answer_rate"] == 1.0
        assert g["abstention"]["precision"] == 0.5 and g["abstention"]["recall"] == 1.0
        assert g["abstention"]["false_abstain_rate"] == pytest.approx(1 / 3, abs=1e-4)
        assert g["latency_p50_s"] == 2.0

    def test_citation_past_end_of_file_is_invalid(self) -> None:
        records = [rec(answer="x", citations=["b.py:40-60"], abstained=False)]
        assert aggregate(records, LENGTHS)["generation"]["citation_validity"] == 0.0


def test_run_end_to_end_with_fakes() -> None:
    cfg = PipelineConfig.model_validate({"name": "t", "chunker": {"size": 8, "overlap": 2}})
    index = build_index(FIXTURE, cfg, HashingEmbedder())
    llm = FakeLLM(lambda s, p: "Hashed with sha256 [src/auth.py:18-20].")
    pipeline = Pipeline(cfg, index, HashingEmbedder(), llm)
    q = Question.model_validate(
        {
            "id": "s-1",
            "repo": "s",
            "type": "lookup",
            "question": "How is the password hash computed with sha256?",
            "gold": [{"path": "src/auth.py", "symbol": "SessionManager.hash_password"}],
            "key_facts": ["sha256"],
        }
    )
    seen: list[str] = []
    records = run(
        [q], {"s": (pipeline, FIXTURE)}, generate=True, progress=lambda i, n, r: seen.append(r.id)
    )
    assert seen == ["s-1"]
    r = records[0]
    assert r.gold == ["src/auth.py:18-20"] and r.citations == ["src/auth.py:18-20"]
    m = aggregate(records, {"s": index.file_lengths})
    assert m["generation"]["citation_precision"] == 1.0
    assert m["generation"]["citation_validity"] == 1.0
    assert Span.parse(r.retrieved[0]).path  # retrieved spans round-trip as strings


class TestReport:
    def _run(self, name: str, split: str, created: str) -> dict[str, object]:
        return {
            "config": {"name": name},
            "split": split,
            "created": created,
            "metrics": {
                "n": 10,
                "retrieval": {"recall@5": 0.5, "mrr": 0.4321},
                "generation": {"abstention": {"f1": 0.25}},
            },
        }

    def test_render_orders_and_formats(self) -> None:
        text = render_tables(
            [self._run("b", "dev", "2026-01-02"), self._run("a", "dev", "2026-01-01")]
        )
        assert "### dev split" in text and "### test split" not in text
        assert text.index("`b`") < text.index("`a`")  # rows keep input order (load_runs sorts)
        assert "50.0%" in text and "0.432" in text and "0.250" in text and "| - |" in text

    def test_update_replaces_block_and_skips_smoke_runs(self, tmp_path: Path) -> None:
        results = tmp_path / "results"
        results.mkdir()
        (results / "p1__dev.json").write_text(json.dumps(self._run("p1", "dev", "2026-01-01")))
        (results / "p1__dev-limit3.json").write_text(json.dumps(self._run("smk", "dev", "2026")))
        runs = load_runs(results)
        assert [r["config"]["name"] for r in runs] == ["p1"]

        md = tmp_path / "RESULTS.md"
        md.write_text(f"# R\nintro\n{START}\nSTALE-BLOCK\n{END}\nfooter\n")
        update_results_md(md, runs)
        out = md.read_text()
        assert "STALE-BLOCK" not in out and "`p1`" in out
        assert out.startswith("# R\nintro\n") and out.endswith("footer\n")


def test_compare_command(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from codeqa.cli import app

    def doc(name: str, retrieved: list[str]) -> dict[str, object]:
        base = {"answerable": True, "gold": ["a.py:10-20"], "retrieved": retrieved}
        return {
            "config": {"name": name},
            "records": [{"id": f"q{i}", **base} for i in range(20)]
            + [{"id": "u", "answerable": False, "gold": [], "retrieved": []}],
        }

    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(doc("base", ["b.py:1-5"])))
    b.write_text(json.dumps(doc("better", ["a.py:12-15"])))
    result = CliRunner().invoke(app, ["eval", "compare", str(a), str(b)])
    assert result.exit_code == 0, result.output
    assert "base -> better  (20 questions)" in result.output
    assert "recall@5       0.000 -> 1.000  diff +1.000" in result.output
    assert "context_recall 0.000 -> 1.000" in result.output  # falls back to top 5


def test_chart_svg_has_one_bar_per_available_step(tmp_path: Path) -> None:
    from codeqa.eval.chart import chart_rows, write_charts

    def run(name: str, r5: float) -> dict[str, object]:
        return {
            "config": {"name": name},
            "split": "test",
            "metrics": {"n": 72, "n_answerable": 57, "retrieval": {"recall@5": r5}},
        }

    runs = [
        run("p1-baseline", 0.336),
        run("p3a-source-prior-retrieval", 0.697),
        run("p3b-rerank-retrieval", 0.689),
        run("unrelated", 0.9),
    ]
    rows = chart_rows(runs)
    assert [(r[1], r[2]) for r in rows] == [(0.336, True), (0.697, True), (0.689, False)]
    light, dark = write_charts(runs, tmp_path)
    svg = light.read_text()
    assert svg.count("<path") == 3 and "69.7%" in svg and "57 answerable" in svg
    assert "not adopted" in svg and "#191919" in dark.read_text()
