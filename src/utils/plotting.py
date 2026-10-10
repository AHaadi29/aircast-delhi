"""
Shared look for every chart in the project, so they read as one set.

Used by scripts/plot_pm25_history.py and the notebooks. Charts are saved to
docs/figures/, which is where the README picks them up.

The colours come from a colour-blind-checked palette: one accent (blue) for
the thing the chart is about, a second colour (orange) only when two things
are compared, and grey for context.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from src.config import ROOT

FIG_DIR = ROOT / "docs" / "figures"

SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"
ACCENT, SECOND, CONTEXT = "#2a78d6", "#eb6834", "#b9b8b1"


def new_chart(width: float = 9, height: float = 4.5, **kwargs):
    """A figure and axes (or several, with nrows/ncols) already styled."""
    fig, axes = plt.subplots(figsize=(width, height), facecolor=SURFACE, **kwargs)
    for ax in (axes.flat if hasattr(axes, "flat") else [axes]):
        style(ax)
    return fig, axes


def style(ax) -> None:
    """Quiet frame: no box, faint horizontal gridlines, small grey tick labels."""
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def title(ax, text: str) -> None:
    ax.set_title(text, loc="left", color=INK, fontsize=13, pad=12)


def save(fig, name: str) -> Path:
    """Save to docs/figures/<name>.png and return the path."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    return path
