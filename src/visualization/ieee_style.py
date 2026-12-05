"""Shared IEEE publication styling for figures."""

from __future__ import annotations

import matplotlib as mpl

SINGLE_COLUMN = 3.5
DOUBLE_COLUMN = 7.16

IEEE_PALETTE = [
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#000000",
]

IEEE_STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "axes.linewidth": 0.8,
    "lines.linewidth": 1.5,
    "lines.markersize": 4,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def apply_ieee_style() -> None:
    """Apply the shared plotting configuration."""
    mpl.rcParams.update(IEEE_STYLE)


def figure_size(width: str = "single", aspect: float = 0.75) -> tuple[float, float]:
    """Return figure dimensions in inches."""
    widths = {"single": SINGLE_COLUMN, "double": DOUBLE_COLUMN}
    if width not in widths:
        raise ValueError(f"Unsupported figure width: {width}")
    if aspect <= 0:
        raise ValueError("Aspect ratio must be positive.")
    w = widths[width]
    return w, w * aspect
