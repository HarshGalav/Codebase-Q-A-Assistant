"""LLM-as-judge for what string matching cannot score: key-fact recall and faithfulness.

* Key-fact recall: for each reference fact of a question, does the answer convey it?
  One call per answer, one yes/no per fact (binary questions are what small judges get right).
* Faithfulness: for each claim of a grounded answer, does the code it cites support it?

The judge is a different model family from the generator (phi3 vs qwen), so it is not
grading its own writing. It is still a small local model, so its verdicts are checked
against human labels with Cohen's kappa (`codeqa eval label-sheet` / `codeqa eval kappa`)
before its numbers are trusted. Verdicts are cached by prompt hash: re-judging is free.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from codeqa.llm import LLM, GenerateOptions, LLMError

FACTS_SYSTEM = """You grade an answer to a question about a code repository against a list of \
reference facts. For each numbered fact, decide whether the answer states it or clearly \
implies it. Be strict: wording may differ, but the essential content must be present. \
A fact the answer contradicts or omits is not supported."""

FAITH_SYSTEM = """You check whether code supports claims. For each numbered claim you get the \
code it cites. A claim is supported only if the shown code itself demonstrates it; general \
knowledge about the project does not count."""


def _verdict_schema(key: str) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "verdicts": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {key: {"type": "integer"}, "supported": {"type": "boolean"}},
                    "required": [key, "supported"],
                },
            }
        },
        "required": ["verdicts"],
    }


def facts_prompt(question: str, answer: str, facts: Sequence[str]) -> str:
    listed = "\n".join(f"{i}. {f}" for i, f in enumerate(facts, start=1))
    return (
        f"Question: {question}\n\nAnswer:\n{answer}\n\nReference facts:\n{listed}\n\n"
        'Return JSON: {"verdicts": [{"fact": 1, "supported": true}, ...]} with one entry per fact.'
    )


def faith_prompt(claims: Sequence[tuple[str, str]]) -> str:
    parts = [
        f"Claim {i}: {text}\nCited code:\n```\n{code}\n```"
        for i, (text, code) in enumerate(claims, start=1)
    ]
    return (
        "\n\n".join(parts)
        + '\n\nReturn JSON: {"verdicts": [{"claim": 1, "supported": true}, ...]} '
        "with one entry per claim."
    )


def parse_verdicts(text: str, key: str, n: int) -> list[bool | None]:
    """One verdict per item; None where the judge gave no usable verdict."""
    out: list[bool | None] = [None] * n
    try:
        items = json.loads(text).get("verdicts", [])
    except (json.JSONDecodeError, AttributeError):
        return out
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        idx, ok = item.get(key), item.get("supported")
        if isinstance(idx, int) and 1 <= idx <= n and isinstance(ok, bool) and out[idx - 1] is None:
            out[idx - 1] = ok
    return out


class CachedJudge:
    """Wraps an LLM with a JSONL cache keyed by (model, system, prompt)."""

    def __init__(self, llm: LLM, model: str, cache_file: Path) -> None:
        self.llm = llm
        self.model = model
        self.cache_file = cache_file
        self._cache: dict[str, str] = {}
        if cache_file.exists():
            for line in cache_file.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                self._cache[row["key"]] = row["text"]

    def ask(self, system: str, prompt: str, schema: dict[str, Any]) -> str:
        key = hashlib.sha256(f"{self.model}\0{system}\0{prompt}".encode()).hexdigest()
        if key not in self._cache:
            result = self.llm.generate(
                system,
                prompt,
                GenerateOptions(
                    model=self.model,
                    temperature=0.0,
                    num_ctx=8192,
                    max_tokens=400,
                    json_schema=schema,
                ),
            )
            self._cache[key] = result.text
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "text": result.text}) + "\n")
        return self._cache[key]

    def _batch(
        self, system: str, prompt: Callable[[Sequence[Any]], str], key: str, items: Sequence[Any]
    ) -> list[bool | None]:
        """Judge all items in one call; re-ask one at a time for any the judge skipped.

        Small judges sometimes return fewer verdicts than items. Asking again about a single
        item almost always gets an answer, so a skip is not silently scored as "unsupported".
        """
        if not items:
            return []
        schema = _verdict_schema(key)
        try:
            verdicts = parse_verdicts(self.ask(system, prompt(items), schema), key, len(items))
        except LLMError:
            verdicts = [None] * len(items)
        for i, verdict in enumerate(verdicts):
            if verdict is None:
                with contextlib.suppress(LLMError):
                    verdicts[i] = parse_verdicts(
                        self.ask(system, prompt([items[i]]), schema), key, 1
                    )[0]
        return verdicts

    def facts(self, question: str, answer: str, facts: Sequence[str]) -> list[bool | None]:
        return self._batch(
            FACTS_SYSTEM, lambda fs: facts_prompt(question, answer, fs), "fact", facts
        )

    def faithfulness(self, claims: Sequence[tuple[str, str]]) -> list[bool | None]:
        return self._batch(FAITH_SYSTEM, faith_prompt, "claim", claims)


@dataclass(frozen=True, slots=True)
class JudgeInputs:
    question: str
    facts: list[str]


def judge_record(
    record: dict[str, Any],
    inputs: JudgeInputs,
    judge: CachedJudge,
    read_span: Callable[[str], str],
) -> dict[str, Any]:
    """Verdicts for one stored record; abstentions are not sent to the judge."""
    out: dict[str, Any] = {"facts": None, "claims": None}
    if record.get("answer") is None or record.get("abstained"):
        return out
    if record["answerable"]:
        out["facts"] = judge.facts(inputs.question, answer_text(record), inputs.facts)
    claims = [c for c in record.get("claims") or [] if c.get("citations")]
    if claims:
        pairs = [(c["text"], "\n...\n".join(read_span(s) for s in c["citations"])) for c in claims]
        out["claims"] = judge.faithfulness(pairs)
    return out


def answer_text(record: dict[str, Any]) -> str:
    """The answer as a reader sees it: the text plus any claims listed under it."""
    claims = [c["text"] for c in record.get("claims") or []]
    return str(record["answer"]) + ("\n" + "\n".join(f"- {c}" for c in claims) if claims else "")


def summarize(records: Sequence[dict[str, Any]], model: str) -> dict[str, Any]:
    """Key-fact recall (abstaining on an answerable question scores 0) and faithfulness."""
    recall_all: list[float] = []
    recall_answered: list[float] = []
    supported = judged_claims = missing = 0
    for r in records:
        j = r.get("judge") or {}
        if r["answerable"]:
            facts = j.get("facts")
            if facts is None:
                recall_all.append(0.0)  # abstained, or no answer: no facts conveyed
            else:
                usable = [v for v in facts if v is not None]
                missing += len(facts) - len(usable)
                score = sum(usable) / len(facts) if facts else 0.0
                recall_all.append(score)
                recall_answered.append(score)
        for v in j.get("claims") or []:
            if v is None:
                missing += 1
            else:
                judged_claims += 1
                supported += v

    def mean(xs: list[float]) -> float | None:
        return round(sum(xs) / len(xs), 4) if xs else None

    return {
        "model": model,
        "key_fact_recall": mean(recall_all),
        "key_fact_recall_answered": mean(recall_answered),
        "faithfulness": round(supported / judged_claims, 4) if judged_claims else None,
        "n_claims_judged": judged_claims,
        "missing_verdicts": missing,
    }
