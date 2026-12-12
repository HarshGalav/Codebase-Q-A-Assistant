import re
from pathlib import Path

import numpy as np
import pytest

from codeqa.chunking.lines import chunk_lines
from codeqa.generation.naive import NOT_FOUND, build_prompt, is_abstention, parse_citations
from codeqa.index.repo_index import RepoIndex, build_index, load_or_build
from codeqa.pipeline import Pipeline
from codeqa.pipeline_config import ChunkerConfig, PipelineConfig
from codeqa.spans import Span
from tests.fakes import FakeLLM, HashingEmbedder

FIXTURE = Path(__file__).parents[1] / "fixtures" / "sample_repo"


class TestLineChunker:
    def test_windows_and_overlap(self) -> None:
        text = "\n".join(f"line {i}" for i in range(1, 26))  # 25 lines
        chunks = chunk_lines("a.py", text, "python", size=10, overlap=2)
        assert [(c.span.start, c.span.end) for c in chunks] == [(1, 10), (9, 18), (17, 25)]
        assert chunks[0].text.splitlines()[0] == "line 1"
        assert chunks[-1].text.splitlines()[-1] == "line 25"
        assert chunks[1].id == "a.py:9-18"

    def test_short_file_is_one_chunk(self) -> None:
        chunks = chunk_lines("a.py", "x = 1\ny = 2\n", "python", size=10, overlap=2)
        assert [str(c.span) for c in chunks] == ["a.py:1-2"]

    def test_blank_windows_skipped(self) -> None:
        text = "a\n" + "\n" * 30 + "b\n"
        spans = [str(c.span) for c in chunk_lines("f", text, "text", size=10, overlap=0)]
        assert spans == ["f:1-10", "f:31-32"]

    def test_text_matches_source_lines(self) -> None:
        source = (FIXTURE / "src" / "auth.py").read_text()
        lines = source.splitlines()
        for c in chunk_lines("src/auth.py", source, "python", size=7, overlap=3):
            assert c.text == "\n".join(lines[c.span.start - 1 : c.span.end])

    @pytest.mark.parametrize(("size", "overlap"), [(0, 0), (5, 5), (5, -1)])
    def test_rejects_bad_params(self, size: int, overlap: int) -> None:
        with pytest.raises(ValueError):
            chunk_lines("a", "x", "text", size=size, overlap=overlap)


class TestCitationParsing:
    @pytest.mark.parametrize(
        ("answer", "expected"),
        [
            ("See [src/auth.py:18-20].", ["src/auth.py:18-20"]),
            ("Two: [a.py:1-5, web/b.js:9-12]", ["a.py:1-5", "web/b.js:9-12"]),
            ("Single line [README.md:3]", ["README.md:3-3"]),
            ("Backticks [`src/x.py`:4-9]", ["src/x.py:4-9"]),
            ("En dash [a.py:4\u20139] and L-style [a.py:L10-L12]", ["a.py:4-9", "a.py:10-12"]),
            ("Reversed [a.py:9-4] is swapped", ["a.py:4-9"]),
            ("Leading dot [./a.py:1-2]", ["a.py:1-2"]),
            ("Dupes [a.py:1-2] [a.py:1-2]", ["a.py:1-2"]),
            ("Python slice x[1:2] and list [1, 2] are not citations", []),
            ("Zero line [a.py:0-3] dropped", []),
            ("Bare a.py:12-30 inline", ["a.py:12-30"]),
            ("in the `lib/utils.js` file at line 241.", ["lib/utils.js:241-241"]),
            ("See src/x.py (lines 3 to 9) for details", ["src/x.py:3-9"]),
            ("Order: b.py:5 then [a.py:1-2]", ["b.py:5-5", "a.py:1-2"]),
            ("Not paths: localhost:3000, 127.0.0.1:8000, ratio 3:4", []),
            ("A file mention without lines like `a.py` is not a citation", []),
        ],
    )
    def test_parse(self, answer: str, expected: list[str]) -> None:
        assert [str(s) for s in parse_citations(answer)] == expected


class TestAbstention:
    @pytest.mark.parametrize(
        "answer",
        [
            NOT_FOUND,
            "  ",
            "The provided context does not contain information about rate limiting.",
            "I cannot determine this from the code shown.",
            "There is no information about JWT in the context.",
        ],
    )
    def test_abstains(self, answer: str) -> None:
        assert is_abstention(answer)

    @pytest.mark.parametrize(
        "answer",
        [
            "Passwords are hashed in `hash_password` [src/auth.py:18-20].",
            # a hedge that still cites code is an answer, not an abstention
            "The context does not show callers, but hashing is in [src/auth.py:18-20].",
        ],
    )
    def test_answers(self, answer: str) -> None:
        assert not is_abstention(answer)


def _config(**chunker: int) -> PipelineConfig:
    return PipelineConfig(name="t", chunker=ChunkerConfig(**chunker))


class TestIndex:
    def test_build_search_roundtrip(self, tmp_path: Path) -> None:
        index = build_index(FIXTURE, _config(size=8, overlap=2), HashingEmbedder())
        assert index.file_lengths["src/auth.py"] == 36
        assert np.allclose(np.linalg.norm(index.vectors, axis=1), 1.0)

        q = HashingEmbedder().embed_query("hash password sha256 hexdigest")
        top = index.search(q, k=3)
        assert top[0].chunk.span.path == "src/auth.py"
        assert top[0].score >= top[1].score >= top[2].score

        index.save(tmp_path / "idx")
        loaded = RepoIndex.load(tmp_path / "idx")
        assert [c.id for c in loaded.chunks] == [c.id for c in index.chunks]
        assert [h.chunk.id for h in loaded.search(q, 3)] == [h.chunk.id for h in top]
        assert loaded.get(top[0].chunk.id) == top[0].chunk

    def test_k_larger_than_index(self) -> None:
        index = build_index(FIXTURE, _config(size=500, overlap=0), HashingEmbedder())
        assert len(index.search(HashingEmbedder().embed_query("x"), k=100)) == len(index.chunks)

    def test_cache_reuse_and_fingerprint(self, tmp_path: Path) -> None:
        builds: list[int] = []

        def factory() -> HashingEmbedder:
            builds.append(1)
            return HashingEmbedder()

        cfg = _config(size=8, overlap=2)
        load_or_build(FIXTURE, tmp_path, cfg, factory)
        load_or_build(FIXTURE, tmp_path, cfg, factory)
        assert len(builds) == 1  # second call served from disk
        load_or_build(FIXTURE, tmp_path, _config(size=9, overlap=2), factory)
        assert len(builds) == 2  # chunking changed -> new fingerprint -> rebuild

    def test_generation_settings_do_not_change_fingerprint(self) -> None:
        a = PipelineConfig(name="a")
        b = PipelineConfig.model_validate({"name": "b", "generation": {"context_k": 9}})
        assert a.index_fingerprint() == b.index_fingerprint()


class TestPipeline:
    def test_answer_flows_context_and_citations(self) -> None:
        cfg = PipelineConfig.model_validate(
            {"name": "t", "chunker": {"size": 8, "overlap": 2}, "generation": {"context_k": 2}}
        )
        index = build_index(FIXTURE, cfg, HashingEmbedder())

        def reply(system: str, prompt: str) -> str:
            first = re.search(r"### (\S+)", prompt)
            assert first is not None
            return f"It is in hash_password [{first.group(1)}] and [ghost.py:1-2]."

        llm = FakeLLM(reply)
        ans = Pipeline(cfg, index, HashingEmbedder(), llm).answer("How is the password hashed?")
        assert len(ans.context) == 2 and len(ans.hits) == cfg.retrieval.top_k
        assert ans.citations[0] == ans.context[0].chunk.span
        assert Span("ghost.py", 1, 2) in ans.citations  # baseline does not filter fakes
        assert not ans.abstained
        system, prompt, options = llm.calls[0]
        assert "NOT_FOUND" in system and "How is the password hashed?" in prompt
        assert options.model == cfg.generation.model and options.temperature == 0.0
        assert set(ans.timings) >= {"retrieve_s", "generate_s", "total_s"}

    def test_retrieval_only_pipeline_refuses_to_answer(self) -> None:
        cfg = _config()
        p = Pipeline(cfg, build_index(FIXTURE, cfg, HashingEmbedder()), HashingEmbedder())
        assert p.retrieve("router")
        with pytest.raises(RuntimeError):
            p.answer("x")


def test_prompt_shows_paths_and_line_numbers() -> None:
    chunks = chunk_lines("web/payments.ts", "export function charge() {}\n", "typescript")
    prompt = build_prompt("Where are charges made?", chunks)
    assert "### web/payments.ts:1-1" in prompt and "```typescript" in prompt
