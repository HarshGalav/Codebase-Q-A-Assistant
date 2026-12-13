"""The LLM judge: prompt building, verdict parsing, caching and score aggregation."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from codeqa.eval.judge import (
    CachedJudge,
    JudgeInputs,
    facts_prompt,
    judge_record,
    parse_verdicts,
    summarize,
)
from tests.fakes import FakeLLM


def all_yes(system: str, prompt: str) -> str:
    key = "fact" if "Reference facts" in prompt else "claim"
    n = len(re.findall(r"^\d+\. " if key == "fact" else r"^Claim \d+:", prompt, re.M))
    return json.dumps({"verdicts": [{key: i, "supported": True} for i in range(1, n + 1)]})


class TestParseVerdicts:
    def test_maps_by_number_and_ignores_junk(self) -> None:
        text = json.dumps(
            {
                "verdicts": [
                    {"fact": 2, "supported": False},
                    {"fact": 1, "supported": True},
                    {"fact": 1, "supported": False},  # duplicate: first one wins
                    {"fact": 9, "supported": True},  # out of range
                    {"fact": 3, "supported": "yes"},  # not a boolean
                ]
            }
        )
        assert parse_verdicts(text, "fact", 3) == [True, False, None]

    @pytest.mark.parametrize("text", ["nope", "[]", '{"verdicts": 5}'])
    def test_unusable_output_gives_none(self, text: str) -> None:
        assert parse_verdicts(text, "fact", 2) == [None, None]


class TestCachedJudge:
    def test_second_identical_question_is_served_from_cache(self, tmp_path: Path) -> None:
        llm = FakeLLM(all_yes)
        cache = tmp_path / "c.jsonl"
        judge = CachedJudge(llm, "phi3", cache)
        assert judge.facts("Q?", "A.", ["f1", "f2"]) == [True, True]
        assert judge.facts("Q?", "A.", ["f1", "f2"]) == [True, True]
        assert len(llm.calls) == 1
        reloaded = CachedJudge(FakeLLM(all_yes), "phi3", cache)
        assert reloaded.facts("Q?", "A.", ["f1", "f2"]) == [True, True]
        assert reloaded.llm.calls == []  # type: ignore[attr-defined]

    def test_facts_prompt_numbers_facts(self) -> None:
        p = facts_prompt("Q?", "A.", ["first", "second"])
        assert "1. first\n2. second" in p


def record(**kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "q",
        "answerable": True,
        "answer": "It hashes.",
        "abstained": False,
        "claims": [],
    }
    return {**base, **kw}


class TestJudgeRecord:
    def test_abstentions_are_not_judged(self, tmp_path: Path) -> None:
        llm = FakeLLM(all_yes)
        judge = CachedJudge(llm, "m", tmp_path / "c.jsonl")
        out = judge_record(record(abstained=True), JudgeInputs("Q", ["f"]), judge, str)
        assert out == {"facts": None, "claims": None} and llm.calls == []

    def test_judges_facts_and_cited_claims_with_their_code(self, tmp_path: Path) -> None:
        llm = FakeLLM(all_yes)
        judge = CachedJudge(llm, "m", tmp_path / "c.jsonl")
        r = record(
            claims=[
                {"text": "uses sha256", "citations": ["a.py:1-2"]},
                {"text": "uncited", "citations": []},
            ]
        )
        out = judge_record(r, JudgeInputs("Q", ["f1"]), judge, lambda s: f"<code {s}>")
        assert out == {"facts": [True], "claims": [True]}
        assert "- uses sha256" in llm.calls[0][1]  # claims are part of the judged answer
        assert "<code a.py:1-2>" in llm.calls[1][1]


class TestSummarize:
    def test_abstaining_on_answerable_scores_zero(self) -> None:
        records = [
            record(judge={"facts": [True, False], "claims": [True, False, None]}),
            record(judge={"facts": None, "claims": None}),  # abstained
            record(answerable=False, judge={"facts": None, "claims": [True]}),
        ]
        s = summarize(records, "phi3")
        assert s["key_fact_recall"] == 0.25  # (0.5 + 0) / 2
        assert s["key_fact_recall_answered"] == 0.5
        assert s["faithfulness"] == pytest.approx(2 / 3, abs=1e-4)
        assert s["n_claims_judged"] == 3 and s["missing_verdicts"] == 1


def test_label_sheet_and_kappa_commands(tmp_path: Path) -> None:
    import yaml
    from typer.testing import CliRunner

    from codeqa.cli import app

    eval_dir = Path(__file__).parents[2] / "eval"
    from codeqa.eval.dataset import load_dataset

    qs = [q for q in load_dataset(eval_dir).questions if q.answerable][:6]
    verdicts = [True, False, True, True, False, True]
    records = [
        {
            "id": q.id,
            "answerable": True,
            "answer": f"answer {i}",
            "claims": [{"text": f"claim {i}"}],
            "judge": {"facts": [verdicts[i]], "claims": None},
        }
        for i, q in enumerate(qs)
    ]
    run = tmp_path / "run.json"
    run.write_text(json.dumps({"records": records}))
    sheet = tmp_path / "sheet.yaml"
    cli = CliRunner()
    out = cli.invoke(app, ["eval", "label-sheet", str(run), "--n", "6", "--out", str(sheet)])
    assert out.exit_code == 0, out.output
    items = yaml.safe_load(sheet.read_text())
    assert len(items) == 6 and all(i["label"] is None for i in items)
    assert all("\n- claim " in i["answer"] for i in items)  # the labeler sees the claims too

    by_id = {r["id"]: r["judge"]["facts"][0] for r in records}
    for i, item in enumerate(items):
        item["label"] = by_id[item["id"]] if i < 5 else not by_id[item["id"]]  # one disagreement
    sheet.write_text(yaml.safe_dump(items))
    out = cli.invoke(app, ["eval", "kappa", str(sheet)])
    assert out.exit_code == 0, out.output
    assert "6 items: raw agreement 83.3%" in out.output


def test_skipped_verdicts_are_asked_again_one_by_one(tmp_path: Path) -> None:
    def reply(system: str, prompt: str) -> str:
        if "2. f2" in prompt:  # the batch call: judge forgets fact 2
            return json.dumps({"verdicts": [{"fact": 1, "supported": True}]})
        return json.dumps({"verdicts": [{"fact": 1, "supported": False}]})  # the retry

    llm = FakeLLM(reply)
    judge = CachedJudge(llm, "m", tmp_path / "c.jsonl")
    assert judge.facts("Q", "A", ["f1", "f2"]) == [True, False]
    assert len(llm.calls) == 2 and "1. f2" in llm.calls[1][1]
