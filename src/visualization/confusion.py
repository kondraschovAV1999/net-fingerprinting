"""Confusion matrix figure generation (absolute + row-normalized)."""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure


def confusion_matrix_figure(cm, labels, normalize: bool = False) -> Figure:
    """Render a confusion matrix heatmap.

    ``normalize=False`` shows raw counts; ``normalize=True`` row-normalizes
    (each row sums to 1) so class imbalance doesn't dominate the color scale.
    """
    n = len(labels)
    display = np.asarray(cm, dtype=float)
    if normalize:
        row_sums = display.sum(axis=1, keepdims=True)
        display = np.divide(
            display, row_sums, out=np.zeros_like(display), where=row_sums != 0
        )

    w = max(6.0, 4.0 + 0.5 * n)
    h = max(5.0, 4.0 + 0.45 * n)
    fig = Figure(figsize=(w, h))
    ax = fig.add_subplot(111)
    vmax = 1.0 if normalize else float(display.max() or 1.0)
    im = ax.imshow(display, cmap="Blues", vmin=0.0, vmax=vmax)
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(n))
    ax.set_xticklabels(labels, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Normalized confusion matrix" if normalize else "Confusion matrix")
    fig.tight_layout()
    return fig


def normalize_confusion_matrix(cm) -> np.ndarray:
    """Row-normalize a confusion matrix (rows sum to 1; all-zero rows stay 0)."""
    cm = np.asarray(cm, dtype=float)
    row_sums = cm.sum(axis=1, keepdims=True)
    return np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0)
