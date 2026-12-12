"""Resolve gold references (``path`` + ``symbol`` or ``lines``) to concrete Spans.

Symbols are dotted paths:
  Python      ``func``, ``Class``, ``Class.method``, ``Outer.Inner.method``, ``MODULE_CONSTANT``
  JS / TS     ``func``, ``Class.method``, or an assignment target such as ``res.send``
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import tree_sitter_javascript
import tree_sitter_typescript
from tree_sitter import Language, Node, Parser

from codeqa.eval.dataset import GoldRef, Question
from codeqa.ingest.files import detect_language
from codeqa.spans import Span

_TS_LANGUAGES = {
    "javascript": Language(tree_sitter_javascript.language()),
    "typescript": Language(tree_sitter_typescript.language_typescript()),
    "tsx": Language(tree_sitter_typescript.language_tsx()),
}


class GoldError(ValueError):
    """A gold reference that does not match the code at the pinned commit."""


@dataclass(frozen=True, slots=True)
class ResolvedQuestion:
    question: Question
    spans: list[Span]


def resolve_ref(ref: GoldRef, repo_root: Path) -> Span:
    file = repo_root / ref.path
    if not file.is_file():
        raise GoldError(f"file not found: {ref.path}")
    source = file.read_text(encoding="utf-8")
    num_lines = len(source.splitlines())

    if ref.lines is not None:
        start, end = ref.lines
        if end > num_lines:
            raise GoldError(f"{ref.path}: lines {start}-{end} exceed file length {num_lines}")
        return Span(ref.path, start, end)

    assert ref.symbol is not None  # guaranteed by GoldRef's validator
    language = detect_language(ref.path)
    if language == "python":
        found = _resolve_python(source, ref.symbol)
    elif language in _TS_LANGUAGES:
        found = _resolve_tree_sitter(source, ref.symbol, _TS_LANGUAGES[language])
    else:
        raise GoldError(f"{ref.path}: symbol lookup unsupported for {language}; use 'lines'")
    if found is None:
        raise GoldError(f"{ref.path}: symbol {ref.symbol!r} not found")
    return Span(ref.path, *found)


def resolve_question(question: Question, repo_root: Path) -> ResolvedQuestion:
    return ResolvedQuestion(question, [resolve_ref(g, repo_root) for g in question.gold])


# --- Python --------------------------------------------------------------------------------

_PyDef = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef


def _resolve_python(source: str, symbol: str) -> tuple[int, int] | None:
    body: list[ast.stmt] = ast.parse(source).body
    *parents, leaf = symbol.split(".")
    for part in parents:
        node = next((n for n in body if isinstance(n, _PyDef) and n.name == part), None)
        if node is None:
            return None
        body = node.body
    for n in body:
        if isinstance(n, _PyDef) and n.name == leaf:
            start = min([d.lineno for d in n.decorator_list] + [n.lineno])
            return start, n.end_lineno or n.lineno
        if isinstance(n, ast.Assign | ast.AnnAssign):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            if any(isinstance(t, ast.Name) and t.id == leaf for t in targets):
                return n.lineno, n.end_lineno or n.lineno
    return None


# --- JavaScript / TypeScript ---------------------------------------------------------------

_DECLARATIONS = {
    "function_declaration",
    "generator_function_declaration",
    "class_declaration",
    "abstract_class_declaration",
    "interface_declaration",
    "type_alias_declaration",
    "enum_declaration",
}


def _resolve_tree_sitter(source: str, symbol: str, language: Language) -> tuple[int, int] | None:
    root = Parser(language).parse(source.encode()).root_node
    parts = symbol.split(".")
    node = _find_ts(root, parts) if len(parts) <= 2 else None
    node = node or _find_assignment(root, symbol)
    if node is None:
        return None
    return node.start_point.row + 1, node.end_point.row + 1


def _find_ts(root: Node, parts: list[str]) -> Node | None:
    for node in _walk(root):
        name = _name_of(node)
        if name != parts[0]:
            continue
        if len(parts) == 1:
            return _statement(node)
        if node.type in {"class_declaration", "abstract_class_declaration", "class"}:
            body = node.child_by_field_name("body")
            for member in body.named_children if body else []:
                if _name_of(member) == parts[1]:
                    return member
    return None


def _name_of(node: Node) -> str | None:
    if node.type in _DECLARATIONS or node.type in {"method_definition", "variable_declarator"}:
        name = node.child_by_field_name("name")
        return name.text.decode() if name and name.text else None
    return None


def _find_assignment(root: Node, target: str) -> Node | None:
    for node in _walk(root):
        if node.type == "assignment_expression":
            left = node.child_by_field_name("left")
            if left is not None and left.text is not None and left.text.decode() == target:
                return _statement(node)
    return None


def _statement(node: Node) -> Node:
    """Widen to the enclosing statement so ``export``/``const`` lines are included."""
    while node.parent is not None and node.parent.type in {
        "variable_declarator",
        "lexical_declaration",
        "variable_declaration",
        "expression_statement",
        "export_statement",
        "assignment_expression",
    }:
        node = node.parent
    return node


def _walk(node: Node) -> list[Node]:
    out, stack = [], [node]
    while stack:
        n = stack.pop()
        out.append(n)
        stack.extend(reversed(n.named_children))
    return out
