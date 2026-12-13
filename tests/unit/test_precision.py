"""Phase 3: source prior, reranking, context expansion and query expansion."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from codeqa.chunking import Chunk
from codeqa.context import SymbolTable, called_names, callee_definitions, defined_names
from codeqa.eval.runner import Record, aggregate
from codeqa.index.repo_index import Hit, build_index
from codeqa.ingest.files import file_role
from codeqa.pipeline import Pipeline
from codeqa.pipeline_config import PipelineConfig
from codeqa.query_expansion import parse_terms
from codeqa.retrieval import Retriever, apply_source_prior
from tests.fakes import FakeLLM, HashingEmbedder

FIXTURE = Path(__file__).parents[1] / "fixtures" / "sample_repo"


def chunk(path: str, start: int, end: int, text: str = "", symbol: str | None = None) -> Chunk:
    return Chunk.make(path, start, end, text, "python", symbol, "function" if symbol else "lines")


def config(**sections: object) -> PipelineConfig:
    base = {
        "name": "t",
        "chunker": {"kind": "ast", "header": True, "min_lines": 1, "max_lines": 10},
        "retrieval": {"mode": "hybrid", "top_k": 5, "candidates": 20},
    }
    for key, value in sections.items():
        merged = {**base.get(key, {}), **value} if isinstance(value, dict) else value  # type: ignore[dict-item]
        base[key] = merged
    return PipelineConfig.model_validate(base)


class TestFileRole:
    @pytest.mark.parametrize(
        ("path", "role"),
        [
            ("src/flask/app.py", "source"),
            ("examples/auth/index.js", "source"),
            ("tests/test_app.py", "test"),
            ("test/app.router.js", "test"),
            ("src/thing.test.ts", "test"),
            ("lib/foo.spec.js", "test"),
            ("test_utils.py", "test"),
            ("README.md", "docs"),
            ("docs/api.rst", "docs"),
            ("docs/conf.py", "docs"),
            ("lib/testing_utils.py", "source"),  # a name containing "test" is not a test
        ],
    )
    def test_roles(self, path: str, role: str) -> None:
        assert file_role(path) == role


class TestSourcePrior:
    def test_demotes_tests_and_docs_only(self) -> None:
        hits = [
            Hit(chunk("tests/test_a.py", 1, 5), 1.0),
            Hit(chunk("README.md", 1, 5), 0.9),
            Hit(chunk("src/a.py", 1, 5), 0.6),
        ]
        out = apply_source_prior(hits, 0.5)
        assert [h.chunk.span.path for h in out] == ["src/a.py", "tests/test_a.py", "README.md"]
        assert [h.score for h in out] == [0.6, 0.5, 0.45]

    def test_weight_one_keeps_order(self) -> None:
        hits = [Hit(chunk("tests/t.py", 1, 2), 0.9), Hit(chunk("src/a.py", 1, 2), 0.8)]
        assert apply_source_prior(hits, 1.0) == hits


class TestCallGraph:
    def test_called_names_skips_keywords_builtins_and_dunders(self) -> None:
        text = "if x(y):\n    return self._send(len(a)) or res.json(obj) + super().__init__()"
        assert called_names(text) == ["x", "_send", "json"]

    def test_defined_names_strips_class_and_part_suffix(self) -> None:
        c = chunk("a.py", 1, 9, symbol="Client.send (part 1/2), Client._send")
        assert defined_names(c) == {"send", "_send"}

    def test_symbol_table_ignores_tests_and_counts_ambiguity(self) -> None:
        table = SymbolTable(
            [
                chunk("src/a.py", 1, 5, symbol="A.send"),
                chunk("src/b.py", 1, 5, symbol="B.send"),
                chunk("tests/test_a.py", 1, 5, symbol="test_send"),
            ]
        )
        assert [c.span.path for c in table.definitions("send")] == ["src/a.py", "src/b.py"]
        assert table.ambiguity("send") == 2
        assert table.definitions("test_send") == []

    def test_callee_definitions_ranks_by_callers_then_relevance(self) -> None:
        helper = chunk("src/h.py", 1, 5, symbol="helper")
        other = chunk("src/o.py", 1, 5, symbol="other")
        rare = chunk("src/r.py", 1, 5, symbol="rare")
        context = [
            chunk("src/a.py", 1, 9, "helper(1); other(2)", symbol="a"),
            chunk("src/b.py", 1, 9, "helper(3); rare(4)", symbol="b"),
        ]
        table = SymbolTable([helper, other, rare, *context])
        relevance = {"src/r.py:1-5": 5.0, "src/o.py:1-5": 1.0}
        picked = callee_definitions(
            context, table, lambda c: relevance.get(c.id, 0.0), limit=2, expand_from=2
        )
        # helper is called by both chunks; rare beats other on question relevance
        assert picked == [helper, rare]

    def test_skips_ambiguous_names_self_calls_and_chunks_in_context(self) -> None:
        defs = [chunk(f"src/m{i}.py", 1, 5, symbol=f"C{i}.get") for i in range(4)]
        recursive = chunk("src/a.py", 1, 9, "walk(node.child); get(k)", symbol="walk")
        known = chunk("src/k.py", 1, 5, symbol="known")
        caller = chunk("src/c.py", 1, 9, "known()", symbol="caller")
        table = SymbolTable([*defs, recursive, known, caller])
        assert callee_definitions([recursive, known, caller], table, lambda c: 0.0, limit=3) == []

    def test_limit_zero_disables(self) -> None:
        c = chunk("src/a.py", 1, 9, "helper()", symbol="a")
        table = SymbolTable([c, chunk("src/h.py", 1, 5, symbol="helper")])
        assert callee_definitions([c], table, lambda c: 0.0, limit=0) == []


class FakeReranker:
    """Scores a document by how often `favourite` occurs in it."""

    def __init__(self, favourite: str) -> None:
        self.favourite = favourite
        self.calls: list[int] = []

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        self.calls.append(len(documents))
        return [float(d.count(self.favourite)) for d in documents]


class TestRetrieverStages:
    def test_rerank_replace_reorders_only_the_candidate_pool(self) -> None:
        cfg = config(retrieval={"rerank": {"candidates": 4}})
        index = build_index(FIXTURE, cfg, HashingEmbedder())
        reranker = FakeReranker("Router")
        hits = Retriever(cfg, index, HashingEmbedder(), reranker=reranker).retrieve("routes")
        assert reranker.calls == [4]
        assert "Router" in hits[0].chunk.text
        assert len(hits) == 5

    def test_rerank_fuse_keeps_retrieval_signal(self) -> None:
        base = config(retrieval={"rerank": {"candidates": 6}})
        fused = config(retrieval={"rerank": {"candidates": 6, "combine": "fuse"}})
        index = build_index(FIXTURE, base, HashingEmbedder())
        plain = Retriever(base, index, HashingEmbedder(), reranker=FakeReranker("zzz"))
        mixed = Retriever(fused, index, HashingEmbedder(), reranker=FakeReranker("zzz"))
        # a reranker that scores everything 0 cannot reorder "replace" (ties keep order),
        # and in "fuse" it contributes an identical ranking, so both match plain retrieval.
        no_rr = Retriever(config(), index, HashingEmbedder()).retrieve("password hash")
        q = "password hash"
        assert [h.chunk.id for h in plain.retrieve(q)] == [h.chunk.id for h in no_rr]
        assert [h.chunk.id for h in mixed.retrieve(q)] == [h.chunk.id for h in no_rr]

    def test_missing_components_fail_fast(self) -> None:
        index = build_index(FIXTURE, config(), HashingEmbedder())
        with pytest.raises(ValueError, match="reranker"):
            Retriever(config(retrieval={"rerank": {}}), index, HashingEmbedder())
        with pytest.raises(ValueError, match="LLM"):
            Retriever(config(retrieval={"query_expansion": {}}), index, HashingEmbedder())

    def test_query_expansion_feeds_terms_to_bm25_only(self) -> None:
        cfg = config(retrieval={"mode": "bm25", "query_expansion": {"max_terms": 2}})
        index = build_index(FIXTURE, cfg, HashingEmbedder())
        llm = FakeLLM(lambda s, p: json.dumps({"terms": ["hash_password", "sha256", "x y"]}))
        r = Retriever(cfg, index, HashingEmbedder(), llm=llm, repo_name="acme/app")
        out = r.run("how are credentials stored?")
        assert out.expansion_terms == ["hash_password", "sha256"]
        assert "acme/app" in llm.calls[0][1]
        assert llm.calls[0][2].json_schema is not None
        assert "hash_password" in out.hits[0].chunk.text
        assert {"expand_s", "search_s"} <= out.timings.keys()


class TestParseTerms:
    def test_keeps_identifiers_dedupes_and_caps(self) -> None:
        text = json.dumps({"terms": ["a_b", "Foo.bar", "a_b", "two words", 3, "res.json", "x"]})
        assert parse_terms(text, 3) == ["a_b", "Foo.bar", "res.json"]

    @pytest.mark.parametrize("text", ["not json", "[1, 2]", '{"terms": "x"}', "{}"])
    def test_malformed_output_gives_no_terms(self, text: str) -> None:
        assert parse_terms(text, 5) == []


class TestPipelineContext:
    def test_expansion_appends_called_definitions(self) -> None:
        cfg = config(
            retrieval={"mode": "bm25"}, context={"k": 1, "expand_callees": 2, "expand_from": 1}
        )
        index = build_index(FIXTURE, cfg, HashingEmbedder())
        pipeline = Pipeline(cfg, index, HashingEmbedder())
        retrieval, ctx = pipeline.prepare("SessionManager login bad password")
        assert "def login" in ctx.chunks[0].text
        # login calls self.hash_password(...) and raises AuthError(...): both come along
        assert ctx.n_expanded == 2
        expanded = "".join(c.text for c in ctx.chunks[1:])
        assert "def hash_password" in expanded and "class AuthError" in expanded
        assert {"retrieve_s", "context_s"} <= retrieval.timings.keys()

    def test_no_expansion_by_default(self) -> None:
        cfg = config(context={"k": 2})
        index = build_index(FIXTURE, cfg, HashingEmbedder())
        retrieval, ctx = Pipeline(cfg, index, HashingEmbedder()).prepare("login")
        assert ctx.n_expanded == 0
        assert ctx.chunks == [h.chunk for h in retrieval.hits[:2]]


class TestContextMetrics:
    def test_context_recall_and_size(self) -> None:
        def rec(context: list[str], gold: list[str], qtype: str) -> Record:
            return Record(
                "q",
                "r",
                qtype,
                True,
                gold,
                retrieved=context[:1],
                scores=[1.0],
                context=context,
                timings={"retrieve_s": 0.5},
            )

        records = [
            rec(["a.py:1-10", "b.py:1-10"], ["b.py:5-6"], "lookup"),
            rec(["a.py:1-10"], ["c.py:1-2", "a.py:3-4"], "multi_hop"),
        ]
        m = aggregate(records, {})
        assert m["context"]["recall"] == 0.75
        assert m["context"]["recall_by_type"] == {"lookup": 1.0, "multi_hop": 0.5}
        assert m["context"]["mean_lines"] == 15
        assert m["retrieval"]["latency_p50_s"] == 0.5
