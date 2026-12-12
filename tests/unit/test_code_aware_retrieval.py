import itertools
import math
from pathlib import Path

import pytest

from codeqa.chunking import Chunk, contextual_header
from codeqa.chunking.ast_chunker import chunk_ast
from codeqa.index.bm25 import BM25, tokenize
from codeqa.index.repo_index import build_index, document_text, embedding_text
from codeqa.pipeline_config import PipelineConfig
from codeqa.retrieval import Retriever, reciprocal_rank_fusion
from tests.fakes import HashingEmbedder

FIXTURE = Path(__file__).parents[1] / "fixtures" / "sample_repo"


def spans(chunks: list[Chunk]) -> list[tuple[str, int, int, str, str | None]]:
    return [(c.span.path, c.span.start, c.span.end, c.kind, c.symbol) for c in chunks]


def read(rel: str) -> str:
    return (FIXTURE / rel).read_text()


class TestAstChunker:
    def test_python_definitions_and_merging(self) -> None:
        chunks = chunk_ast("src/auth.py", read("src/auth.py"), "python", min_lines=3)
        assert spans(chunks) == [
            # module docstring + imports + constant merged with the tiny AuthError class
            ("src/auth.py", 1, 9, "group", "AuthError"),
            ("src/auth.py", 12, 29, "class", "SessionManager"),
            ("src/auth.py", 32, 36, "function", "require_login"),
        ]

    def test_large_class_splits_into_header_and_methods(self) -> None:
        chunks = chunk_ast(
            "src/auth.py", read("src/auth.py"), "python", max_lines=10, min_lines=1, merge_max=10
        )
        by_symbol = {c.symbol: (c.span.start, c.span.end, c.kind) for c in chunks}
        assert by_symbol["SessionManager"] == (12, 12, "class")
        # decorator line is part of the method chunk
        assert by_symbol["SessionManager.hash_password"] == (18, 20, "method")
        assert by_symbol["SessionManager.login"] == (22, 25, "method")
        assert by_symbol["SessionManager.Token"] == (27, 29, "class")

    def test_javascript_forms(self) -> None:
        chunks = chunk_ast("web/server.js", read("web/server.js"), "javascript", min_lines=1)
        by_symbol = {c.symbol: (c.span.start, c.span.end, c.kind) for c in chunks}
        assert by_symbol["createServer"] == (5, 7, "function")
        assert by_symbol["res.json"] == (9, 15, "function")  # JSDoc attached (starts at 9)
        assert by_symbol["Router"] == (17, 25, "class")
        assert by_symbol["retry"] == (27, 31, "function")  # const retry = async () => ...

    def test_typescript(self) -> None:
        chunks = chunk_ast("web/payments.ts", read("web/payments.ts"), "typescript", min_lines=1)
        assert {c.symbol: c.kind for c in chunks} == {
            "Payment": "type",
            "PaymentError": "class",
            "charge": "function",
        }

    def test_long_function_split_keeps_name_and_covers_everything(self) -> None:
        body = "\n".join(f"    x{i} = {i}" for i in range(100))
        text = f"def big():\n{body}\n    return x0\n"
        chunks = chunk_ast("big.py", text, "python", max_lines=40)
        assert [c.symbol for c in chunks] == [f"big (part {i}/4)" for i in range(1, 5)]
        assert chunks[0].span.start == 1 and chunks[-1].span.end == 102
        for a, b in itertools.pairwise(chunks):
            assert b.span.start <= a.span.end  # windows overlap: no line is lost

    def test_chunk_text_is_exact_source(self) -> None:
        source = read("web/server.js")
        lines = source.splitlines()
        for c in chunk_ast("web/server.js", source, "javascript"):
            assert c.text == "\n".join(lines[c.span.start - 1 : c.span.end])

    def test_fallback_for_unsupported_language(self) -> None:
        chunks = chunk_ast("README.md", read("README.md"), "markdown")
        assert [c.kind for c in chunks] == ["lines"]


class TestTokenizer:
    def test_splits_identifiers_and_keeps_whole(self) -> None:
        assert tokenize("save_session clearCookie HTTPServer") == [
            "save_session", "save", "session",
            "clearcookie", "clear", "cookie",
            "httpserver", "http", "server",
        ]  # fmt: skip

    def test_stopwords_plurals_and_short_tokens(self) -> None:
        assert tokenize("Where are the cookies set? def x(self): return a") == ["cookie"]

    def test_query_and_code_meet(self) -> None:
        assert set(tokenize("session cookies")) <= set(tokenize("def save_session(): COOKIE"))


class TestBM25:
    def test_hand_computed_score(self) -> None:
        docs = [["cookie", "session"], ["cookie"], ["redirect", "url", "url"]]
        bm = BM25(docs, k1=1.2, b=0.75)
        avg = (2 + 1 + 3) / 3
        idf = math.log(1 + (3 - 1 + 0.5) / (1 + 0.5))  # "session" is in 1 of 3 docs
        expected = idf * 1 * 2.2 / (1 + 1.2 * (1 - 0.75 + 0.75 * 2 / avg))
        assert bm.scores(["session"])[0] == pytest.approx(expected, rel=1e-5)

    def test_ranking_and_zero_scores_dropped(self) -> None:
        bm = BM25([["cookie", "session"], ["cookie"], ["redirect"]])
        hits = bm.search(["session", "cookie"], k=5)
        assert [i for i, _ in hits] == [0, 1]  # doc 2 matches nothing: not returned
        assert bm.search(["unknown"], k=5) == []

    def test_rare_terms_weigh_more(self) -> None:
        bm = BM25([["common", "rare"], ["common"], ["common"], ["common"]])
        assert bm.idf["rare"] > bm.idf["common"]


def test_reciprocal_rank_fusion() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "d"]], k=60)
    assert [i for i, _ in fused] == ["b", "a", "d", "c"]
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)


class TestRetriever:
    def _retriever(self, mode: str, header: bool = True) -> Retriever:
        cfg = PipelineConfig.model_validate(
            {
                "name": "t",
                "chunker": {"kind": "ast", "min_lines": 1, "header": header},
                "retrieval": {"mode": mode, "top_k": 3},
            }
        )
        return Retriever(cfg, build_index(FIXTURE, cfg, HashingEmbedder()), HashingEmbedder())

    @pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
    def test_modes_find_the_function(self, mode: str) -> None:
        hits = self._retriever(mode).retrieve("where is the payment charged")
        assert hits and len(hits) <= 3
        assert any(h.chunk.symbol == "charge" for h in hits)

    def test_header_lets_bm25_match_on_file_path(self) -> None:
        # "web" appears only in the paths web/server.js and web/payments.ts, never in code
        with_header = self._retriever("bm25", header=True).retrieve("web")
        without = self._retriever("bm25", header=False).retrieve("web")
        assert with_header and all(h.chunk.span.path.startswith("web/") for h in with_header)
        assert without == []

    def test_document_text_includes_header_only_when_enabled(self) -> None:
        chunk = Chunk.make("a/b.py", 1, 2, "x = 1", "python", "Foo.bar", "method")
        on = PipelineConfig.model_validate({"name": "t", "chunker": {"header": True}})
        off = PipelineConfig(name="t")
        assert document_text(chunk, on) == "File: a/b.py\nmethod: Foo.bar\nx = 1"
        assert document_text(chunk, off) == "x = 1"
        assert embedding_text(chunk, on).startswith(contextual_header(chunk))
