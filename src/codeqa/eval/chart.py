"""The README chart: test-split Recall@5 after each design step, as a static SVG.

Pure Python (no plotting library): a horizontal bar per step, in pipeline order. Steps that
were measured but not adopted are drawn in recessive gray and say "not adopted" in their
label, so identity never rests on color alone. Light and dark variants are written, for
GitHub's <picture> prefers-color-scheme switch. Each bar has a <title> tooltip.
"""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any

# (label, run name, adopted) in pipeline order
STEPS: list[tuple[str, str, bool]] = [
    ("Baseline: 40-line windows, dense search", "p1-baseline", True),
    ("+ AST chunks (one per function/class)", "p2a-ast-retrieval", True),
    ("+ file / symbol headers", "p2b-ast-header-retrieval", True),
    ("+ BM25 hybrid search (RRF)", "p2c-hybrid-retrieval", True),
    ("+ source-file prior", "p3a-source-prior-retrieval", True),
    ("+ cross-encoder rerank (not adopted)", "p3b-rerank-retrieval", False),
    ("+ LLM query expansion (not adopted)", "p3d-query-expansion-retrieval", False),
]


@dataclass(frozen=True, slots=True)
class Theme:
    surface: str
    text: str
    muted: str
    grid: str
    bar: str
    bar_off: str


LIGHT = Theme("#ffffff", "#191919", "#666666", "#e6e6e6", "#257de0", "#b3b3b3")
DARK = Theme("#191919", "#efefef", "#9c9c9c", "#333333", "#3a8ef0", "#5c5c5c")


def chart_rows(runs: list[dict[str, Any]], split: str = "test") -> list[tuple[str, float, bool]]:
    by_name = {r["config"]["name"]: r for r in runs if r["split"] == split}
    rows = []
    for label, name, adopted in STEPS:
        run = by_name.get(name)
        if run is not None:
            rows.append((label, float(run["metrics"]["retrieval"]["recall@5"]), adopted))
    return rows


def _bar_path(x: float, y: float, w: float, h: float, r: float = 4.0) -> str:
    """Square at the baseline (left), 4px rounded at the data end (right)."""
    r = min(r, w, h / 2)
    return (
        f"M{x:.1f},{y:.1f} H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} "
        f"V{y + h - r:.1f} Q{x + w:.1f},{y + h:.1f} {x + w - r:.1f},{y + h:.1f} H{x:.1f} Z"
    )


def render_svg(rows: list[tuple[str, float, bool]], theme: Theme, n_questions: int) -> str:
    label_w, plot_w, value_w = 300, 330, 56
    row_h, bar_h, top, bottom = 34, 20, 58, 44
    width = label_w + plot_w + value_w + 24
    height = top + row_h * len(rows) + bottom
    x0 = label_w + 12
    font = "font-family='-apple-system,Segoe UI,Helvetica,Arial,sans-serif'"
    parts = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' "
        f"viewBox='0 0 {width} {height}' role='img' {font} "
        f"aria-label='Recall at 5 on the test split after each design step'>",
        f"<rect width='{width}' height='{height}' fill='{theme.surface}' rx='8'/>",
        f"<text x='16' y='26' font-size='15' font-weight='600' fill='{theme.text}'>"
        "Retrieval Recall@5 after each design step</text>",
        f"<text x='16' y='45' font-size='12' fill='{theme.muted}'>Test split, {n_questions} "
        "answerable questions over flask, httpx and express</text>",
    ]
    for pct in (0, 25, 50, 75, 100):  # recessive grid with axis labels
        gx = x0 + plot_w * pct / 100
        parts.append(
            f"<line x1='{gx:.1f}' y1='{top - 4}' x2='{gx:.1f}' y2='{height - bottom + 4}' "
            f"stroke='{theme.grid}' stroke-width='1'/>"
        )
        parts.append(
            f"<text x='{gx:.1f}' y='{height - bottom + 20}' font-size='11' "
            f"fill='{theme.muted}' text-anchor='middle'>{pct}%</text>"
        )
    for i, (label, value, adopted) in enumerate(rows):
        y = top + i * row_h + (row_h - bar_h) / 2
        w = max(plot_w * value, 1.0)
        color = theme.bar if adopted else theme.bar_off
        tip = escape(f"{label}: Recall@5 {value:.1%}")
        parts.append(
            f"<g><title>{tip}</title>"
            f"<text x='{label_w}' y='{y + bar_h / 2 + 4:.1f}' font-size='12.5' "
            f"fill='{theme.text if adopted else theme.muted}' text-anchor='end'>"
            f"{escape(label)}</text>"
            f"<path d='{_bar_path(x0, y, w, bar_h)}' fill='{color}'/>"
            f"<text x='{x0 + w + 6:.1f}' y='{y + bar_h / 2 + 4:.1f}' font-size='12' "
            f"font-weight='600' fill='{theme.text if adopted else theme.muted}'>"
            f"{value:.1%}</text></g>"
        )
    parts.append("</svg>")
    return "".join(parts)


def write_charts(runs: list[dict[str, Any]], out_dir: Path) -> list[Path]:
    rows = chart_rows(runs)
    if not rows:
        return []
    test = next(r for r in runs if r["split"] == "test")
    n = int(test["metrics"].get("n_answerable", test["metrics"]["n"]))
    paths = []
    for name, theme in (("light", LIGHT), ("dark", DARK)):
        path = out_dir / f"ablation-{name}.svg"
        path.write_text(render_svg(rows, theme, n), encoding="utf-8")
        paths.append(path)
    return paths
