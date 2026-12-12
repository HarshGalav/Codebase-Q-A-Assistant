"""The evaluation dataset: questions about pinned repositories, with gold locations and facts.

Layout on disk (human-reviewable YAML):

    eval/repos.yaml            repo key -> GitHub repo, release tag, pinned commit SHA
    eval/datasets/<repo>.yaml  list of questions for that repo

Gold locations name a *symbol* (``Flask.wsgi_app``) or an explicit line range. Symbols keep the
file readable for a reviewer and are resolved to line ranges at the pinned commit (see gold.py).
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from enum import StrEnum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

DEV_FRACTION = 0.4


class QuestionType(StrEnum):
    LOOKUP = "lookup"  # "where is X defined/handled?"; one location
    CONCEPTUAL = "conceptual"  # "how does X work?"; needs understanding, often one area
    MULTI_HOP = "multi_hop"  # needs two or more locations connected together
    UNANSWERABLE = "unanswerable"  # plausible, but the code does not contain the answer


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class GoldRef(_Strict):
    path: str
    symbol: str | None = None
    lines: tuple[int, int] | None = None

    @model_validator(mode="after")
    def _one_locator(self) -> GoldRef:
        if (self.symbol is None) == (self.lines is None):
            raise ValueError(f"{self.path}: give exactly one of 'symbol' or 'lines'")
        if self.lines and not 1 <= self.lines[0] <= self.lines[1]:
            raise ValueError(f"{self.path}: bad line range {self.lines}")
        return self


class Question(_Strict):
    id: str
    repo: str
    type: QuestionType
    question: str = Field(min_length=10)
    gold: list[GoldRef] = Field(default_factory=list)
    key_facts: list[str] = Field(default_factory=list)
    notes: str | None = None

    @property
    def answerable(self) -> bool:
        return self.type is not QuestionType.UNANSWERABLE

    @model_validator(mode="after")
    def _consistent(self) -> Question:
        if self.answerable and (not self.gold or not self.key_facts):
            raise ValueError(f"{self.id}: answerable questions need gold refs and key_facts")
        if not self.answerable and self.gold:
            raise ValueError(f"{self.id}: unanswerable questions must not have gold refs")
        if self.type is QuestionType.MULTI_HOP and len(self.gold) < 2:
            raise ValueError(f"{self.id}: multi_hop questions need at least two gold refs")
        return self


class PinnedRepo(_Strict):
    github: str  # owner/name
    tag: str
    sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    language: str


class Dataset(_Strict):
    repos: dict[str, PinnedRepo]
    questions: list[Question]

    @model_validator(mode="after")
    def _integrity(self) -> Dataset:
        dupes = [i for i, n in Counter(q.id for q in self.questions).items() if n > 1]
        if dupes:
            raise ValueError(f"duplicate question ids: {dupes}")
        unknown = {q.repo for q in self.questions} - set(self.repos)
        if unknown:
            raise ValueError(f"questions reference unknown repos: {sorted(unknown)}")
        return self

    def split(self, name: Literal["dev", "test", "all"]) -> list[Question]:
        if name == "all":
            return list(self.questions)
        dev_ids = dev_split_ids(self.questions)
        return [q for q in self.questions if (q.id in dev_ids) == (name == "dev")]

    def stats(self) -> dict[str, dict[str, int]]:
        dev_ids = dev_split_ids(self.questions)
        table: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for q in self.questions:
            table[q.repo][q.type.value] += 1
            table[q.repo]["dev" if q.id in dev_ids else "test"] += 1
            table[q.repo]["total"] += 1
        return {repo: dict(row) for repo, row in sorted(table.items())}


def dev_split_ids(questions: list[Question], dev_fraction: float = DEV_FRACTION) -> set[str]:
    """Deterministic split, stratified by (repo, type) so both splits keep the same mix.

    Within each group, questions are ordered by a hash of their id and the first fraction
    goes to dev. Adding a question never moves an existing one between splits unless it
    lands in the same group and shifts the cut by one.
    """
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for q in questions:
        groups[(q.repo, q.type.value)].append(q.id)
    dev: set[str] = set()
    for ids in groups.values():
        ordered = sorted(ids, key=lambda i: hashlib.sha256(i.encode()).hexdigest())
        dev.update(ordered[: round(len(ordered) * dev_fraction)])
    return dev


def load_dataset(eval_dir: Path) -> Dataset:
    repos_raw = yaml.safe_load((eval_dir / "repos.yaml").read_text(encoding="utf-8"))
    questions: list[dict[str, object]] = []
    for f in sorted((eval_dir / "datasets").glob("*.yaml")):
        try:
            questions.extend(yaml.safe_load(f.read_text(encoding="utf-8")) or [])
        except yaml.YAMLError as e:
            raise ValueError(f"{f}: invalid YAML: {e}") from None
    return Dataset.model_validate({"repos": repos_raw, "questions": questions})
