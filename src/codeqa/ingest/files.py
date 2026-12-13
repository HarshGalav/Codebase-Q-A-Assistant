"""Decide which files in a checkout are worth indexing, and record why the rest are not.

Every skip is recorded with a reason so "why didn't it find X?" always has an answer.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Literal

import pathspec

# Directories that hold dependencies, build output or tooling state, never project logic.
IGNORED_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        "vendor",
        "third_party",
        "bower_components",
        "dist",
        "build",
        "out",
        "target",
        "coverage",
        "htmlcov",
        "site-packages",
        "__pycache__",
        ".venv",
        "venv",
        "env",
        ".tox",
        ".nox",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".idea",
        ".vscode",
        ".next",
        ".nuxt",
        ".cache",
    }
)

LOCKFILES = frozenset(
    {
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "npm-shrinkwrap.json",
        "poetry.lock",
        "uv.lock",
        "Pipfile.lock",
        "pdm.lock",
        "Cargo.lock",
        "Gemfile.lock",
        "composer.lock",
        "go.sum",
        "bun.lockb",
    }
)

BINARY_EXTENSIONS = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".bmp",
        ".ico",
        ".icns",
        ".webp",
        ".svg",
        ".pdf",
        ".zip",
        ".gz",
        ".tgz",
        ".bz2",
        ".xz",
        ".7z",
        ".tar",
        ".rar",
        ".jar",
        ".war",
        ".whl",
        ".woff",
        ".woff2",
        ".ttf",
        ".otf",
        ".eot",
        ".mp3",
        ".mp4",
        ".mov",
        ".avi",
        ".wav",
        ".so",
        ".dylib",
        ".dll",
        ".exe",
        ".bin",
        ".o",
        ".a",
        ".pyc",
        ".class",
        ".db",
        ".sqlite",
    }
)

LANGUAGE_BY_EXTENSION = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".tsx": "tsx",
    ".go": "go",
    ".java": "java",
    ".kt": "kotlin",
    ".rs": "rust",
    ".rb": "ruby",
    ".php": "php",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".swift": "swift",
    ".scala": "scala",
    ".sh": "shell",
    ".bash": "shell",
    ".md": "markdown",
    ".rst": "rst",
    ".txt": "text",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".json": "json",
    ".ini": "ini",
    ".cfg": "ini",
    ".html": "html",
    ".css": "css",
    ".sql": "sql",
}
LANGUAGE_BY_NAME = {"Dockerfile": "dockerfile", "Makefile": "make"}

# Minified/generated code: a single very long line, or lines far longer than humans write.
MAX_LINE_CHARS = 2000
MAX_AVG_LINE_CHARS = 300


@dataclass(frozen=True, slots=True)
class SourceFile:
    path: str  # repo-relative, POSIX separators
    language: str
    size: int
    num_lines: int


@dataclass(frozen=True, slots=True)
class Skipped:
    path: str
    reason: str


@dataclass(slots=True)
class ScanResult:
    files: list[SourceFile] = field(default_factory=list)
    skipped: list[Skipped] = field(default_factory=list)

    def skip_summary(self) -> Counter[str]:
        return Counter(s.reason for s in self.skipped)


def detect_language(path: str) -> str:
    p = PurePosixPath(path)
    return LANGUAGE_BY_NAME.get(p.name) or LANGUAGE_BY_EXTENSION.get(p.suffix.lower(), "text")


def scan_repo(root: Path, *, max_file_bytes: int = 1_000_000) -> ScanResult:
    """Walk ``root`` and classify every file as indexable or skipped (with a reason)."""
    result = ScanResult()
    gitignore = _load_gitignore(root)

    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root).as_posix()
        rel_dir = "" if rel_dir == "." else rel_dir + "/"

        kept_dirs = []
        for d in sorted(dirnames):
            if d in IGNORED_DIRS:
                result.skipped.append(Skipped(rel_dir + d + "/", "ignored_dir"))
            elif gitignore.match_file(rel_dir + d + "/"):
                result.skipped.append(Skipped(rel_dir + d + "/", "gitignore"))
            else:
                kept_dirs.append(d)
        dirnames[:] = kept_dirs  # prune the walk in place

        for name in sorted(filenames):
            rel = rel_dir + name
            outcome = _classify(root / rel, rel, gitignore, max_file_bytes)
            if isinstance(outcome, Skipped):
                result.skipped.append(outcome)
            else:
                result.files.append(outcome)
    return result


def read_text(root: Path, path: str) -> str:
    return (root / path).read_text(encoding="utf-8")


def _classify(
    abs_path: Path, rel: str, gitignore: pathspec.GitIgnoreSpec, max_file_bytes: int
) -> SourceFile | Skipped:
    name = abs_path.name
    if abs_path.is_symlink():
        return Skipped(rel, "symlink")
    if gitignore.match_file(rel):
        return Skipped(rel, "gitignore")
    if name in LOCKFILES:
        return Skipped(rel, "lockfile")
    if abs_path.suffix.lower() in BINARY_EXTENSIONS:
        return Skipped(rel, "binary_extension")
    if ".min." in name:
        return Skipped(rel, "minified")
    size = abs_path.stat().st_size
    if size > max_file_bytes:
        return Skipped(rel, "too_large")
    raw = abs_path.read_bytes()
    if b"\x00" in raw[:8192]:
        return Skipped(rel, "binary_content")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return Skipped(rel, "not_utf8")
    lines = text.splitlines()
    if lines and (
        max(map(len, lines)) > MAX_LINE_CHARS or len(text) / len(lines) > MAX_AVG_LINE_CHARS
    ):
        return Skipped(rel, "minified")
    if not text.strip():
        return Skipped(rel, "empty")
    return SourceFile(rel, detect_language(rel), size, len(lines))


def _load_gitignore(root: Path) -> pathspec.GitIgnoreSpec:
    gi = root / ".gitignore"
    lines = gi.read_text(encoding="utf-8", errors="replace").splitlines() if gi.is_file() else []
    return pathspec.GitIgnoreSpec.from_lines(lines)


_DOC_EXTENSIONS = frozenset({".md", ".rst", ".txt", ".adoc"})
_TEST_DIRS = frozenset({"test", "tests", "__tests__", "spec", "specs", "testing"})


def file_role(path: str) -> Literal["source", "test", "docs"]:
    """Rough role of a file from its path alone: tests, prose documentation, or source.

    Tests and docs repeat the identifiers of the code they describe, so they compete with
    the implementation in retrieval. Examples count as source: they are runnable code.
    """
    p = PurePosixPath(path)
    parts = {part.lower() for part in p.parts[:-1]}
    name = p.name.lower()
    if parts & _TEST_DIRS or name.startswith("test_") or re.search(r"[._-](test|spec)\.", name):
        return "test"
    if p.suffix.lower() in _DOC_EXTENSIONS or "docs" in parts or "doc" in parts:
        return "docs"
    return "source"
