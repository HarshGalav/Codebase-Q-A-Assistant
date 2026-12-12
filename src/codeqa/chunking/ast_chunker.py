"""Structure-aware chunking with tree-sitter: one chunk per function, method or class.

Rules, applied to each container (a module, or the body of a large class):
  * A definition becomes its own chunk. Comments directly above it (docstrings, JSDoc)
    are attached to it.
  * A class that fits in ``max_lines`` stays whole. A larger class becomes a header chunk
    (signature, docstring, attributes) plus one chunk per method, each named
    ``Class.method``.
  * Code between definitions (imports, constants, module-level statements) is grouped into
    "module" chunks of up to ``max_lines``.
  * A single definition longer than ``max_lines`` is split into overlapping windows that
    keep its name.
  * Adjacent tiny chunks in the same scope are merged, so a dozen one-line constants
    don't become a dozen near-empty chunks.

Unsupported languages, and non-code files, fall back to line windows.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cache

import tree_sitter_javascript
import tree_sitter_python
import tree_sitter_typescript
from tree_sitter import Language, Node, Parser

from codeqa.chunking import Chunk
from codeqa.chunking.lines import chunk_lines

_FUNCTION_VALUES = {"function_expression", "function", "arrow_function", "generator_function"}
_JS_FAMILY = {"javascript", "typescript", "tsx"}


@cache
def _parser(language: str) -> Parser:
    lang = {
        "python": lambda: Language(tree_sitter_python.language()),
        "javascript": lambda: Language(tree_sitter_javascript.language()),
        "typescript": lambda: Language(tree_sitter_typescript.language_typescript()),
        "tsx": lambda: Language(tree_sitter_typescript.language_tsx()),
    }[language]()
    return Parser(lang)


SUPPORTED_LANGUAGES = frozenset({"python", *_JS_FAMILY})


@dataclass(frozen=True, slots=True)
class _Piece:
    start: int  # 0-based row, inclusive
    end: int  # 0-based row, inclusive
    symbol: str | None
    kind: str
    scope: str | None  # the enclosing class (or None at module level); merges stay in-scope

    @property
    def size(self) -> int:
        return self.end - self.start + 1


@dataclass(frozen=True, slots=True)
class _Definition:
    name: str | None
    kind: str
    body: Node | None  # a class body, for splitting large classes


def chunk_ast(
    path: str,
    text: str,
    language: str,
    *,
    max_lines: int = 60,
    min_lines: int = 8,
    merge_max: int = 40,
    fallback_size: int = 40,
    fallback_overlap: int = 10,
) -> list[Chunk]:
    def fallback() -> list[Chunk]:
        return chunk_lines(path, text, language, size=fallback_size, overlap=fallback_overlap)

    if language not in SUPPORTED_LANGUAGES or not text.strip():
        return fallback()
    root = _parser(language).parse(text.encode("utf-8")).root_node
    walker = _Walker(language, max_lines)
    pieces = walker.container(root.named_children, scope=None, in_class=False)
    if not pieces:
        return fallback()
    pieces = _merge_small(_split_large(pieces, max_lines), min_lines, merge_max)

    lines = text.splitlines()
    chunks = []
    for p in pieces:
        end = min(p.end, len(lines) - 1)
        body = "\n".join(lines[p.start : end + 1])
        if body.strip():
            chunks.append(Chunk.make(path, p.start + 1, end + 1, body, language, p.symbol, p.kind))
    return chunks


class _Walker:
    def __init__(self, language: str, max_lines: int) -> None:
        self.language = language
        self.max_lines = max_lines

    def container(self, children: list[Node], scope: str | None, in_class: bool) -> list[_Piece]:
        pieces: list[_Piece] = []
        other: list[Node] = []  # non-definition statements waiting to be grouped
        comments: list[Node] = []  # comments waiting to see if a definition follows

        def flush_other() -> None:
            pieces.extend(self._group_other(other, scope))
            other.clear()

        for node in children:
            if node.type == "comment":
                comments.append(node)
                continue
            d = self._definition(node, in_class)
            if d is None:
                other.extend(comments)
                comments.clear()
                other.append(node)
                continue

            # Attach the run of comments that ends on the line just above the definition.
            start = node.start_point.row
            while comments and comments[-1].end_point.row >= start - 1:
                start = comments.pop().start_point.row
            other.extend(comments)
            comments.clear()
            flush_other()

            qualified = f"{scope}.{d.name}" if scope and d.name else d.name
            end = node.end_point.row
            if d.kind == "class" and d.body is not None and end - start + 1 > self.max_lines:
                pieces.extend(self._split_class(start, d.body, qualified))
            else:
                pieces.append(_Piece(start, end, qualified, d.kind, scope))

        other.extend(comments)
        flush_other()
        return pieces

    def _split_class(self, start: int, body: Node, qualified: str | None) -> list[_Piece]:
        # Python's body block starts on the line after `class X:`; a JS/TS class body
        # starts at the `{` on the signature line.
        header_end = body.start_point.row - (1 if self.language == "python" else 0)
        header = _Piece(start, max(start, header_end), qualified, "class", qualified)
        members = self.container(body.named_children, scope=qualified, in_class=True)
        return [header, *[m for m in members if m.end > header.end]]

    def _group_other(self, nodes: list[Node], scope: str | None) -> list[_Piece]:
        kind = "module" if scope is None else "block"
        groups: list[_Piece] = []
        for n in nodes:
            s, e = n.start_point.row, n.end_point.row
            last = groups[-1] if groups else None
            if last is not None and e - last.start + 1 <= self.max_lines:
                groups[-1] = replace(last, end=max(last.end, e))
            else:
                groups.append(_Piece(s, e, None, kind, scope))
        return groups

    def _definition(self, node: Node, in_class: bool) -> _Definition | None:
        if self.language == "python":
            return self._python_definition(node, in_class)
        return self._js_definition(node, in_class)

    def _python_definition(self, node: Node, in_class: bool) -> _Definition | None:
        if node.type == "decorated_definition":
            inner = node.child_by_field_name("definition")
            return self._python_definition(inner, in_class) if inner else None
        if node.type == "function_definition":
            return _Definition(_name(node), "method" if in_class else "function", None)
        if node.type == "class_definition":
            return _Definition(_name(node), "class", node.child_by_field_name("body"))
        return None

    def _js_definition(self, node: Node, in_class: bool) -> _Definition | None:
        t = node.type
        if t == "export_statement":
            decl = node.child_by_field_name("declaration")
            return self._js_definition(decl, in_class) if decl else None
        if t in {"function_declaration", "generator_function_declaration"}:
            return _Definition(_name(node), "function", None)
        if t in {"class_declaration", "abstract_class_declaration", "class"}:
            return _Definition(_name(node), "class", node.child_by_field_name("body"))
        if t == "method_definition":
            return _Definition(_name(node), "method", None)
        if t in {"interface_declaration", "type_alias_declaration", "enum_declaration"}:
            return _Definition(_name(node), "type", None)
        if t in {"lexical_declaration", "variable_declaration"}:
            declarators = [c for c in node.named_children if c.type == "variable_declarator"]
            if len(declarators) == 1:
                value = declarators[0].child_by_field_name("value")
                if value is not None and value.type in _FUNCTION_VALUES | {"class"}:
                    kind = "class" if value.type == "class" else "function"
                    body = value.child_by_field_name("body") if kind == "class" else None
                    return _Definition(_name(declarators[0]), kind, body)
            return None
        if t == "expression_statement" and node.named_children:
            expr = node.named_children[0]
            if expr.type == "assignment_expression":
                right = expr.child_by_field_name("right")
                left = expr.child_by_field_name("left")
                if right is not None and right.type in _FUNCTION_VALUES and left is not None:
                    return _Definition(_text(left), "function", None)
            # e.g. defineGetter(req, 'ip', function ip() { ... }): a multi-line block of logic
            if expr.type == "call_expression" and node.end_point.row - node.start_point.row >= 2:
                first_line = _text(node).splitlines()[0].strip()
                return _Definition(first_line[:80], "block", None)
        return None


def _name(node: Node) -> str | None:
    name = node.child_by_field_name("name")
    return _text(name) if name is not None else None


def _text(node: Node) -> str:
    return node.text.decode("utf-8", "replace") if node.text else ""


def _split_large(pieces: list[_Piece], max_lines: int, overlap: int = 10) -> list[_Piece]:
    out: list[_Piece] = []
    for p in pieces:
        if p.size <= max_lines:
            out.append(p)
            continue
        starts = [p.start]
        while starts[-1] + max_lines - 1 < p.end:  # until a window reaches the end
            starts.append(starts[-1] + max_lines - overlap)
        for i, s in enumerate(starts, 1):
            symbol = f"{p.symbol} (part {i}/{len(starts)})" if p.symbol else None
            out.append(_Piece(s, min(s + max_lines - 1, p.end), symbol, p.kind, p.scope))
    return out


def _merge_small(pieces: list[_Piece], min_lines: int, merge_max: int) -> list[_Piece]:
    out: list[_Piece] = []
    for p in pieces:
        prev = out[-1] if out else None
        if (
            prev is not None
            and prev.scope == p.scope
            and (prev.size < min_lines or p.size < min_lines)
            and p.end - prev.start + 1 <= merge_max
            and p.start > prev.end
        ):
            names = [n for n in (prev.symbol, p.symbol) if n]
            out[-1] = _Piece(
                prev.start,
                p.end,
                ", ".join(names)[:160] if names else None,
                prev.kind if prev.kind == p.kind else "group",
                p.scope,
            )
        else:
            out.append(p)
    return out
