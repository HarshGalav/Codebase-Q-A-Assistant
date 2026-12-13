import subprocess
from pathlib import Path

import pytest

from codeqa.ingest.fetch import FetchError, RepoRef, fetch_repo
from codeqa.ingest.files import detect_language, scan_repo
from codeqa.spans import Span

SHA = "a" * 40


class TestRepoRef:
    @pytest.mark.parametrize(
        ("spec", "expected"),
        [
            ("pallets/flask", RepoRef("pallets", "flask")),
            ("pallets/flask@3.1.3", RepoRef("pallets", "flask", "3.1.3")),
            ("https://github.com/pallets/flask", RepoRef("pallets", "flask")),
            ("https://github.com/pallets/flask.git", RepoRef("pallets", "flask")),
            ("https://github.com/pallets/flask/", RepoRef("pallets", "flask")),
            ("https://github.com/encode/httpx/tree/master", RepoRef("encode", "httpx", "master")),
            ("git@github.com:expressjs/express.git", RepoRef("expressjs", "express")),
            (f"a/b@{SHA}", RepoRef("a", "b", SHA)),
        ],
    )
    def test_parse(self, spec: str, expected: RepoRef) -> None:
        assert RepoRef.parse(spec) == expected

    @pytest.mark.parametrize("spec", ["flask", "https://gitlab.com/a/b/c/d", ""])
    def test_rejects(self, spec: str) -> None:
        with pytest.raises(ValueError):
            RepoRef.parse(spec)


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def upstream(tmp_path: Path) -> Path:
    repo = tmp_path / "upstream"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "main")
    (repo / "hello.py").write_text("print('hi')\n")
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    return repo


class TestFetch:
    def test_fetches_and_caches_by_sha(self, upstream: Path, tmp_path: Path) -> None:
        cache = tmp_path / "cache"
        co = fetch_repo(RepoRef("o", "r", "main"), cache, url=str(upstream))
        assert co.sha == _git(upstream, "rev-parse", "HEAD")
        assert co.path == cache / "o__r" / co.sha
        assert (co.path / "hello.py").read_text() == "print('hi')\n"
        assert [p.name for p in (cache / "o__r").iterdir()] == [co.sha]  # temp dir cleaned

        # A cached SHA is served without the network: the bogus URL is never contacted.
        again = fetch_repo(RepoRef("o", "r", co.sha), cache, url="/nonexistent")
        assert again.path == co.path

    def test_annotated_tag_resolves_to_its_commit(self, upstream: Path, tmp_path: Path) -> None:
        _git(upstream, "-c", "user.name=t", "-c", "user.email=t@t", "tag", "-a", "v1", "-m", "v1")
        assert _git(upstream, "rev-parse", "v1") != _git(upstream, "rev-parse", "HEAD")
        co = fetch_repo(RepoRef("o", "r", "v1"), tmp_path / "cache", url=str(upstream))
        assert co.sha == _git(upstream, "rev-parse", "HEAD")  # the commit, not the tag object

    def test_bad_ref_raises_and_cleans_up(self, upstream: Path, tmp_path: Path) -> None:
        cache = tmp_path / "cache"
        with pytest.raises(FetchError):
            fetch_repo(RepoRef("o", "r", "no-such-branch"), cache, url=str(upstream))
        assert list((cache / "o__r").iterdir()) == []


class TestScan:
    def test_classifies_files(self, tmp_path: Path) -> None:
        root = tmp_path / "repo"
        files = {
            "src/app.py": "def main():\n    return 1\n",
            "web/index.ts": "export const x = 1;\n",
            "README.md": "# hi\n",
            "node_modules/lib/index.js": "module.exports = 1;\n",
            "package-lock.json": "{}\n",
            "dist/bundle.js": "var a;\n",
            "static/app.min.js": "var a;\n",
            "static/packed.js": "x" * 5000 + "\n",
            "secrets/key.txt": "s3cret\n",
            "empty.py": "\n",
            ".gitignore": "secrets/\n*.log\n",
            "debug.log": "noise\n",
        }
        for rel, text in files.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text)
        (root / "logo.png").write_bytes(b"\x89PNG\x00\x00")
        (root / "data.bin2").write_bytes(b"abc\x00def")
        (root / "latin1.txt").write_bytes("caf\xe9".encode("latin-1"))
        (root / "huge.py").write_text("x = 1\n" * 50)

        result = scan_repo(root, max_file_bytes=200)
        kept = {f.path: f for f in result.files}
        assert set(kept) == {"src/app.py", "web/index.ts", "README.md", ".gitignore"}
        assert kept["src/app.py"].language == "python"
        assert kept["src/app.py"].num_lines == 2

        reasons = {s.path: s.reason for s in result.skipped}
        assert reasons == {
            "node_modules/": "ignored_dir",
            "dist/": "ignored_dir",
            "secrets/": "gitignore",
            "debug.log": "gitignore",
            "package-lock.json": "lockfile",
            "static/app.min.js": "minified",
            "static/packed.js": "too_large",
            "logo.png": "binary_extension",
            "data.bin2": "binary_content",
            "latin1.txt": "not_utf8",
            "huge.py": "too_large",
            "empty.py": "empty",
        }

    def test_minified_by_line_length(self, tmp_path: Path) -> None:
        (tmp_path / "gen.js").write_text("x" * 3000 + "\n")
        assert scan_repo(tmp_path).skipped[0].reason == "minified"

    def test_fixture_repo(self) -> None:
        root = Path(__file__).parents[1] / "fixtures" / "sample_repo"
        langs = {f.path: f.language for f in scan_repo(root).files}
        assert langs == {
            "README.md": "markdown",
            "src/auth.py": "python",
            "web/server.js": "javascript",
            "web/payments.ts": "typescript",
        }


@pytest.mark.parametrize(
    ("path", "lang"),
    [("a/b.py", "python"), ("x.TSX", "tsx"), ("Dockerfile", "dockerfile"), ("LICENSE", "text")],
)
def test_detect_language(path: str, lang: str) -> None:
    assert detect_language(path) == lang


class TestSpan:
    def test_overlap(self) -> None:
        assert Span("a", 1, 5).overlaps(Span("a", 5, 9))
        assert not Span("a", 1, 5).overlaps(Span("a", 6, 9))
        assert not Span("a", 1, 5).overlaps(Span("b", 1, 5))

    @pytest.mark.parametrize(("start", "end"), [(0, 1), (5, 4)])
    def test_invalid(self, start: int, end: int) -> None:
        with pytest.raises(ValueError):
            Span("a", start, end)
