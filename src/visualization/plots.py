"""Bar chart generation for MLflow metric comparison."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from visualization.ieee_style import IEEE_PALETTE, apply_ieee_style, figure_size


def bar_chart(df: pd.DataFrame, metric: str, out_path: Path) -> Path:
    """Render one bar chart for ``metric`` (sorted descending) and save it as a PDF."""
    apply_ieee_style()

    label_col = "label" if "label" in df.columns else "model"
    data = df[[label_col, metric]].dropna().reset_index(drop=True)
    if data.empty:
        raise ValueError(f"No runs have a value for metric {metric!r}")
    data = data.sort_values(metric, ascending=False).reset_index(drop=True)

    values = data[metric].to_numpy(dtype=float)
    x = list(range(len(values)))
    top = max(1.0, float(values.max()) * 1.15)

    fig, ax = plt.subplots(figsize=figure_size("single", aspect=0.7))
    ax.bar(x, values, width=0.6, color=IEEE_PALETTE[0])
    ax.set_xticks(x)
    ax.set_xticklabels(
        data[label_col].tolist(), rotation=45, ha="right", rotation_mode="anchor"
    )
    # ax.set_ylabel(metric)
    ax.set_ylim(0, top)
    for xi, value in zip(x, values):
        ax.text(xi, value, f"{value:.3f}", ha="center", va="bottom", fontsize=8)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
