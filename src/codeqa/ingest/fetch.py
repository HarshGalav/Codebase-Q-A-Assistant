"""Fetch a GitHub repository at one commit into a local, content-addressed cache.

Checkouts live at ``<repos_dir>/<owner>__<name>/<sha>``. Keying by commit SHA makes every
index and every eval number reproducible: the same SHA always means the same code.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_URL_RE = re.compile(
    r"^(?:https?://github\.com/|git@github\.com:)?"
    r"(?P<owner>[A-Za-z0-9_.-]+)/(?P<name>[A-Za-z0-9_.-]+?)(?:\.git)?"
    r"(?:/tree/(?P<tree_ref>[^\s]+?))?(?:@(?P<at_ref>[^\s/]+))?/?$"
)


class FetchError(RuntimeError):
    """Raised when a repository cannot be fetched."""


@dataclass(frozen=True, slots=True)
class RepoRef:
    owner: str
    name: str
    ref: str | None = None  # branch, tag or commit SHA; None means the default branch

    @classmethod
    def parse(cls, spec: str) -> RepoRef:
        """Parse ``owner/name``, ``owner/name@ref`` or a github.com URL (optionally /tree/<ref>)."""
        match = _URL_RE.match(spec.strip())
        if not match:
            raise ValueError(f"not a GitHub repository: {spec!r}")
        return cls(match["owner"], match["name"], match["tree_ref"] or match["at_ref"])

    @property
    def slug(self) -> str:
        return f"{self.owner}__{self.name}"

    @property
    def clone_url(self) -> str:
        return f"https://github.com/{self.owner}/{self.name}.git"

    def __str__(self) -> str:
        return f"{self.owner}/{self.name}" + (f"@{self.ref}" if self.ref else "")


@dataclass(frozen=True, slots=True)
class Checkout:
    repo: RepoRef
    sha: str
    path: Path


def fetch_repo(repo: RepoRef, repos_dir: Path, *, url: str | None = None) -> Checkout:
    """Shallow-fetch ``repo`` at its ref and return the cached checkout.

    ``url`` overrides the clone URL (used by tests to fetch from a local repository).
    A full commit SHA that is already cached is returned without touching the network.
    """
    repo_dir = repos_dir / repo.slug
    if repo.ref and _SHA_RE.match(repo.ref) and (repo_dir / repo.ref).is_dir():
        return Checkout(repo, repo.ref, repo_dir / repo.ref)

    repo_dir.mkdir(parents=True, exist_ok=True)
    tmp = repo_dir / f".tmp-{uuid.uuid4().hex}"
    try:
        _git(["init", "-q", str(tmp)])
        source = url or repo.clone_url
        _git(["fetch", "-q", "--depth", "1", "--no-tags", source, repo.ref or "HEAD"], cwd=tmp)
        # ^{commit} peels annotated tags: their own SHA is not the commit's
        sha = _git(["rev-parse", "FETCH_HEAD^{commit}"], cwd=tmp)
        target = repo_dir / sha
        if not target.is_dir():
            _git(["-c", "advice.detachedHead=false", "checkout", "-q", "FETCH_HEAD"], cwd=tmp)
            tmp.rename(target)
        return Checkout(repo, sha, target)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _git(args: list[str], cwd: Path | None = None) -> str:
    proc = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise FetchError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout.strip()
