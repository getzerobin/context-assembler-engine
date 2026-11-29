"""Plots of answer quality versus token budget.

Colours: the first categorical slots of the dataviz reference palette in fixed order (each
method keeps its colour in every chart), validated with the skill's checker (CVD and
normal-vision separation pass; contrast vs white is below 3:1 for slots 2-5, so every line
is also direct-labelled and has its own marker, and RESULTS.md carries the numbers as a
table). Reference points (oracle, no context) are neutral grey.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only, no display
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {
    "adaptive": "#257de0",
    "static": "#f47230",
    "global": "#6a4ce2",
    "truncate_oldest": "#00b894",
    "arrival_order_fill": "#f2a600",
}
MARKERS = {
    "adaptive": "o",
    "static": "s",
    "global": "P",
    "truncate_oldest": "^",
    "arrival_order_fill": "D",
}
REF_STYLE = {"oracle": ("#666666", "*"), "no_context": ("#999999", "X")}
TEXT, GRID = "#191919", "#e6e6e6"

# (mean, lo, hi) per budget
Series = Mapping[int, tuple[float, float, float]]


def _style(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT, labelsize=9)


def quality_vs_budget(
    series: Mapping[str, Series],
    out: Path,
    *,
    ylabel: str,
    title: str,
    refs: Mapping[str, tuple[int, float, float, float]] | None = None,
    budgets: Sequence[int] = (1000, 2000, 4000, 8000),
) -> None:
    """One line per method with a shaded 95% CI band, direct labels at the right end;
    ``refs`` are single reference points ``name -> (budget, mean, lo, hi)``."""
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    _style(ax)
    ends: list[tuple[float, str, str]] = []
    for m, s in series.items():
        xs = [b for b in budgets if b in s]
        mean = [s[b][0] for b in xs]
        lo = [s[b][1] for b in xs]
        hi = [s[b][2] for b in xs]
        c = COLORS.get(m, "#444444")
        ax.fill_between(xs, lo, hi, color=c, alpha=0.14, linewidth=0)
        ax.plot(xs, mean, color=c, linewidth=2, marker=MARKERS.get(m, "o"), markersize=6,
                markeredgecolor="white", markeredgewidth=1.5, label=m)  # fmt: skip
        ends.append((mean[-1], m, c))
    # direct labels at the right end, spread to a minimum gap, then shifted back down as a
    # group so none leaves the axes (series often converge at the largest budget)
    ends.sort()
    y0, y1 = ax.get_ylim()
    gap = 0.055 * (y1 - y0)
    placed: list[float] = []
    for y, _m, _c in ends:
        placed.append(max(y, placed[-1] + gap) if placed else y)
    overflow = placed[-1] - y1 if placed else 0.0
    if overflow > 0:
        placed = [p - overflow for p in placed]
        for i in range(len(placed) - 2, -1, -1):  # keep the gap after shifting
            placed[i] = min(placed[i], placed[i + 1] - gap)
    for (y, m, c), py in zip(ends, placed, strict=True):
        ax.annotate(
            m, (budgets[-1], y), xytext=(budgets[-1] * 1.12, py), textcoords="data",
            va="center", fontsize=8.5, color=TEXT, annotation_clip=False,
            arrowprops={"arrowstyle": "-", "color": c, "lw": 0.8, "shrinkA": 0, "shrinkB": 4},
        )  # fmt: skip
    for name, (b, mean, lo, hi) in (refs or {}).items():
        c, mk = REF_STYLE.get(name, ("#777777", "o"))
        ax.errorbar(
            [b], [mean], yerr=[[mean - lo], [hi - mean]], fmt=mk, color=c, markersize=9,
            capsize=3, linewidth=1.2, label=f"{name} (at {b // 1000}k)",
        )  # fmt: skip
        ax.annotate(
            name.replace("_", " "), (b, mean), xytext=(-10, 0), textcoords="offset points",
            ha="right", va="center", fontsize=8, color=c,
        )  # fmt: skip
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(budgets), [f"{b // 1000}k" for b in budgets])
    ax.minorticks_off()
    ax.set_xlim(budgets[0] / 1.25, budgets[-1] * 2.3)
    ax.set_xlabel("token budget (prompt)", color=TEXT, fontsize=9.5)
    ax.set_ylabel(ylabel, color=TEXT, fontsize=9.5)
    ax.set_title(title, color=TEXT, fontsize=10.5, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(0.80, 0.0))
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    plt.close(fig)
