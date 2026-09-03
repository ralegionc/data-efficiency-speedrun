"""Shared figure style. One palette across every chart so they read as a system.

Categorical hues are assigned in FIXED slot order and never cycled. The palette
is validated for colour-vision deficiency separation (worst adjacent pair
ΔE 9.1 protan, ≥8 target) and for the normal-vision floor (22.9, ≥15). Three
slots sit below 3:1 contrast on the light surface, so every chart here ships
visible direct labels and the report prints the same numbers as a table.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
          "#e87ba4", "#008300", "#4a3aa7", "#e34948"]

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"

STATUS = {"good": "#0ca30c", "warning": "#fab219",
          "serious": "#ec835a", "critical": "#d03b3b"}


def apply() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "sans-serif",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": BASELINE,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 2.0,
        "lines.markersize": 5,
    })


def series(i: int) -> str:
    """Fixed-order slot lookup. Past slot 8, fold into 'Other' -- do not cycle."""
    if i >= len(SERIES):
        raise IndexError(
            f"slot {i} exceeds the 8-hue categorical palette. Fold the extra "
            f"series into 'Other', facet, or use small multiples."
        )
    return SERIES[i]


def save(fig, path, dpi: int = 160) -> None:
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    print(f"[fig] {path}")
