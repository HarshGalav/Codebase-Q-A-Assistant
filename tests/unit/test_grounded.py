"""Phase 4: structured output parsing, the citation verifier, the abstain gate and its tuning."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from codeqa.chunking import Chunk
from codeqa.eval.runner import Record, aggregate, tune_gate
from codeqa.generation.grounded import SCHEMA, ParsedAnswer, RawClaim, build_prompt, parse_answer
from codeqa.index.repo_index import build_index
from codeqa.pipeline import GATED_MESSAGE, Pipeline
from codeqa.pipeline_config import PipelineConfig
from codeqa.spans import Span
from codeqa.verify import Vocabulary, mentions, verify
from tests.fakes import FakeLLM, HashingEmbedder

FIXTURE = Path(__file__).parents[1] / "fixtures" / "sample_repo"

CONTEXT = [
    Chunk.make("src/auth.py", 18, 20, "def hash_password(p): return sha256(p)", "python"),
    Chunk.make("src/auth.py", 22, 25, "def login(user): hash_password(user)", "python"),
]
VOCAB = Vocabulary(c.text for c in CONTEXT)


class TestPrompt:
    def test_blocks_are_numbered_with_location_and_symbol(self) -> None:
        c = Chunk.make("a.py", 3, 9, "x = 1", "python", "Foo.bar", "method")
        prompt = build_prompt("Q?", [c])
        assert "[1] a.py:3-9 (method Foo.bar)\n```python\nx = 1\n```" in prompt
        assert prompt.endswith("Question: Q?")

    def test_schema_asks_for_the_verdict_last(self) -> None:
        assert list(SCHEMA["properties"]) == ["answer", "claims", "answerable"]


class TestParseAnswer:
    def test_well_formed(self) -> None:
        text = json.dumps(
            {
                "answer": "It hashes.",
                "claims": [{"text": "uses sha256", "citations": [1, 1, 2]}],
                "answerable": True,
            }
        )
        parsed = parse_answer(text)
        assert parsed.answer == "It hashes." and parsed.answerable
        assert parsed.claims == [RawClaim("uses sha256", [1, 2])]

    def test_drops_malformed_claims_and_citations(self) -> None:
        text = json.dumps(
            {
                "answer": "x",
                "claims": [{"text": "ok", "citations": [1, "2", None]}, {"citations": [1]}, 3],
                "answerable": "yes",
            }
        )
        parsed = parse_answer(text)
        assert parsed.claims == [RawClaim("ok", [1])]
        assert parsed.answerable is True  # non-boolean verdict -> default, not a crash

    @pytest.mark.parametrize("text", ["not json at all", "[1, 2]"])
    def test_non_json_is_kept_as_text(self, text: str) -> None:
        parsed = parse_answer(text)
        assert parsed.parse_error and parsed.answer == text and parsed.claims == []


class TestVerifier:
    def test_mentions_and_vocabulary(self) -> None:
        assert mentions("call `login()` then `hash_password` and `login()`") == [
            "login()",
            "hash_password",
        ]
        assert VOCAB.knows("hash_password") and VOCAB.knows("login(user)")
        assert VOCAB.knows("sha256")
        assert not VOCAB.knows("verify_token")
        assert not VOCAB.knows("auth.verify_token")  # every word must exist

    def test_maps_block_numbers_to_spans_and_rejects_out_of_range(self) -> None:
        parsed = ParsedAnswer(
            "Passwords use `hash_password`.",
            [RawClaim("hashed with `sha256`", [1, 7]), RawClaim("login hashes", [2, 0])],
        )
        result = verify(parsed, CONTEXT, VOCAB)
        assert [c.citations for c in result.claims] == [
            [Span("src/auth.py", 18, 20)],
            [Span("src/auth.py", 22, 25)],
        ]
        assert [c.invalid_refs for c in result.claims] == [[7], [0]]
        assert result.n_invalid_refs == 2
        assert all(c.verified for c in result.claims)
        assert result.citations == [Span("src/auth.py", 18, 20), Span("src/auth.py", 22, 25)]

    def test_unknown_identifier_or_no_citation_makes_a_claim_unverified(self) -> None:
        parsed = ParsedAnswer(
            "It calls `verify_token`.",
            [
                RawClaim("`verify_token` checks it", [1]),
                RawClaim("uncited claim", []),
                RawClaim("only a bad ref", [9]),
                RawClaim("fine", [2]),
            ],
        )
        result = verify(parsed, CONTEXT, VOCAB)
        assert [c.verified for c in result.claims] == [False, False, False, True]
        assert result.unknown_identifiers == ["verify_token"]
        assert result.n_unverified == 3
        assert result.citations == [Span("src/auth.py", 22, 25)]  # verified claims only


def grounded_config(**generation: object) -> PipelineConfig:
    return PipelineConfig.model_validate(
        {
            "name": "g",
            "chunker": {"kind": "ast", "header": True, "min_lines": 1, "max_lines": 10},
            "retrieval": {"mode": "hybrid", "top_k": 5, "candidates": 20},
            "context": {"k": 2},
            "generation": {"mode": "grounded", **generation},
        }
    )


class TestGroundedPipeline:
    def test_answer_carries_verified_citations(self) -> None:
        cfg = grounded_config()
        index = build_index(FIXTURE, cfg, HashingEmbedder())
        reply = json.dumps(
            {
                "answer": "`SessionManager.login` compares hashes.",
                "claims": [
                    {"text": "login calls `hash_password`", "citations": [1]},
                    {"text": "uses `bcrypt_verify`", "citations": [2]},
                ],
                "answerable": True,
            }
        )
        llm = FakeLLM(lambda s, p: reply)
        ans = Pipeline(cfg, index, HashingEmbedder(), llm).answer(
            "How does login check a password?"
        )
        assert llm.calls[0][2].json_schema is not None
        assert ans.citations == [ans.context[0].span]
        assert [c.verified for c in ans.claims] == [True, False]
        assert ans.unknown_identifiers == ["bcrypt_verify"]
        assert not ans.abstained and not ans.gated
        assert "dense_top" in ans.signals

    def test_unanswerable_verdict_drops_citations(self) -> None:
        cfg = grounded_config()
        index = build_index(FIXTURE, cfg, HashingEmbedder())
        reply = json.dumps(
            {
                "answer": "No OAuth here.",
                "claims": [{"text": "x", "citations": [1]}],
                "answerable": False,
            }
        )
        ans = Pipeline(cfg, index, HashingEmbedder(), FakeLLM(lambda s, p: reply)).answer("OAuth?")
        assert ans.abstained and ans.citations == []

    def test_gate_abstains_without_calling_the_llm(self) -> None:
        cfg = grounded_config(abstain_below=1.01)  # cosine never reaches this
        index = build_index(FIXTURE, cfg, HashingEmbedder())
        llm = FakeLLM(lambda s, p: "{}")
        ans = Pipeline(cfg, index, HashingEmbedder(), llm).answer("anything")
        assert ans.gated and ans.abstained and ans.text == GATED_MESSAGE
        assert llm.calls == []

    def test_gate_lets_confident_questions_through(self) -> None:
        cfg = grounded_config(abstain_below=-1.0)
        index = build_index(FIXTURE, cfg, HashingEmbedder())
        llm = FakeLLM(lambda s, p: json.dumps({"answer": "a", "claims": [], "answerable": True}))
        ans = Pipeline(cfg, index, HashingEmbedder(), llm).answer("login password")
        assert not ans.gated and len(llm.calls) == 1


class TestTuneGate:
    @staticmethod
    def rec(answerable: bool, value: float) -> dict[str, object]:
        return {"answerable": answerable, "signals": {"dense_top": value}}

    def test_threshold_respects_false_abstain_budget(self) -> None:
        records = [self.rec(True, v / 10) for v in range(1, 11)]  # 0.1 ... 1.0
        records += [self.rec(False, 0.05), self.rec(False, 0.15), self.rec(False, 0.9)]
        choice = tune_gate(records, max_false_abstain=0.2)  # may refuse 2 of 10
        assert choice.threshold == pytest.approx(0.3)
        assert choice.false_abstain_rate == pytest.approx(0.2)
        assert choice.unanswerable_caught == pytest.approx(2 / 3)

    def test_zero_budget_refuses_no_answerable_question(self) -> None:
        records = [self.rec(True, 0.5), self.rec(True, 0.7), self.rec(False, 0.4)]
        choice = tune_gate(records, max_false_abstain=0.0)
        assert choice.threshold == 0.5 and choice.false_abstain_rate == 0.0
        assert choice.unanswerable_caught == 1.0


class TestVerifierMetrics:
    def test_aggregate_reports_verifier_stats(self) -> None:
        def rec(
            answerable: bool, abstained: bool, claims: list[bool], unknown: list[str]
        ) -> Record:
            return Record(
                "q",
                "r",
                "lookup",
                answerable,
                ["a.py:1-5"] if answerable else [],
                retrieved=["a.py:1-5"],
                scores=[1.0],
                answer="x",
                citations=["a.py:1-5"] if any(claims) else [],
                abstained=abstained,
                claims=[{"verified": v, "invalid_refs": [], "citations": []} for v in claims],
                unknown_identifiers=unknown,
                timings={"total_s": 1.0},
            )

        records = [
            rec(True, False, [True, False], ["ghost"]),
            rec(True, False, [True], []),
            rec(False, True, [], []),
        ]
        records[2].parse_error = True
        m = aggregate(records, {"r": {"a.py": 10}})["generation"]
        assert m["verifier"] == {
            "n_claims": 3,
            "unverified_claim_rate": pytest.approx(1 / 3, abs=1e-4),
            "invalid_block_refs": 0,
            "answers_with_unknown_identifier": 0.5,
            "parse_errors": 1,
        }
