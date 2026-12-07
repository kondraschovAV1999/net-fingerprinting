"""Classification metrics comparing predicted labels against ground truth.

``evaluate_metrics`` is used by the 1D-CNN and the notebook; ``compute_metrics`` and the
report helpers below it are used by ``train.py`` for the classical classifiers.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)


def evaluate_metrics(
    y_true: Sequence | np.ndarray,
    y_pred: Sequence | np.ndarray,
    class_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute accuracy, precision, recall and F1 from true vs. predicted labels.

    Args:
        y_true: Ground-truth labels. Pass ``y_true``/``y_pred`` by keyword --
            swapping them silently swaps precision and recall.
        y_pred: Predicted labels, same length as ``y_true``.
        class_names: Optional list where ``class_names[i]`` names integer class ``i``.
            If given, every class is reported even if it is absent from both arrays.
            If omitted, classes are the sorted unique labels seen in either array.

    Returns:
        A dict with:
            ``accuracy``;
            ``precision_macro``, ``recall_macro``, ``f1_macro`` (each class counts equally);
            ``precision_weighted``, ``recall_weighted``, ``f1_weighted`` (weighted by support);
            ``per_class``: DataFrame of precision, recall, f1, support indexed by class name;
            ``confusion_matrix``: DataFrame with rows = true class, columns = predicted class.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if class_names is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
        class_names = [str(label) for label in labels]
    else:
        labels = np.arange(len(class_names))

    metrics: dict[str, Any] = {"accuracy": accuracy_score(y_true, y_pred)}

    for avg in ("macro", "weighted"):
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average=avg, zero_division=0
        )
        metrics[f"precision_{avg}"] = precision
        metrics[f"recall_{avg}"] = recall
        metrics[f"f1_{avg}"] = f1

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    metrics["per_class"] = pd.DataFrame(
        {"precision": precision, "recall": recall, "f1": f1, "support": support},
        index=class_names,
    )
    metrics["confusion_matrix"] = pd.DataFrame(
        confusion_matrix(y_true, y_pred, labels=labels),
        index=[f"true_{name}" for name in class_names],
        columns=[f"pred_{name}" for name in class_names],
    )
    return metrics


def compute_metrics(
    y_true: Any, y_pred: Any, zero_division: int = 0
) -> dict[str, float]:
    """Return summary metrics: accuracy, macro-F1, weighted-F1."""
    report = classification_report(
        y_true, y_pred, output_dict=True, zero_division=zero_division
    )
    return {
        "accuracy": float(report["accuracy"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
    }


def full_report(y_true: Any, y_pred: Any, zero_division: int = 0) -> dict[str, Any]:
    """Return the full per-class + aggregate ``classification_report`` dict."""
    return classification_report(
        y_true, y_pred, output_dict=True, zero_division=zero_division
    )


def confusion_matrix_list(
    y_true: Any, y_pred: Any, labels: Optional[Any] = None
) -> list[list[int]]:
    """Return the confusion matrix as a nested list."""
    return confusion_matrix(y_true, y_pred, labels=labels).tolist()


def accuracy(y_true: Any, y_pred: Any) -> float:
    """Return accuracy as a float."""
    return float(accuracy_score(y_true, y_pred))


def open_world_metrics(
    y_true: Any, y_pred: Any, zero_division: int = 0
) -> dict[str, float]:
    """Return open-world metrics.

    ``known_accuracy`` and ``known_f1_macro`` measure classification of known
    flows (a known flow predicted ``"unknown"`` counts as a miss).
    ``unknown_rejection_rate`` measures how often unknown flows are rejected.
    ``rejection_x_known_f1`` is their product: a single score balancing
    rejecting unknowns against classifying knowns.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    known = y_true != "unknown"
    unknown = ~known

    if known.any():
        known_accuracy = float((y_pred[known] == y_true[known]).mean())
        known_labels = sorted(set(y_true[known]))
        known_f1 = float(
            f1_score(
                y_true[known],
                y_pred[known],
                labels=known_labels,
                average="macro",
                zero_division=zero_division,
            )
        )
    else:
        known_accuracy = 0.0
        known_f1 = 0.0

    unknown_rejection = (
        float((y_pred[unknown] == "unknown").mean()) if unknown.any() else 0.0
    )
    return {
        "known_accuracy": known_accuracy,
        "known_f1_macro": known_f1,
        "unknown_rejection_rate": unknown_rejection,
        "rejection_x_known_f1": unknown_rejection * known_f1,
    }


def confusion_matrix_dataframe(y_true: Any, y_pred: Any) -> pd.DataFrame:
    """Return a labeled confusion matrix (rows = true, columns = predicted)."""
    labels = sorted(set(y_true))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return pd.DataFrame(cm, index=labels, columns=labels)


def report_to_dataframe(report: dict[str, Any]) -> pd.DataFrame:
    """Flatten a ``classification_report`` dict into a tidy DataFrame.

    Rows are classes, averages, and ``accuracy``; columns are ``precision``,
    ``recall``, ``f1_score`` and ``support`` (plus ``accuracy`` for the scalar
    accuracy row).
    """
    records: list[dict[str, Any]] = []
    for label, values in report.items():
        if isinstance(values, dict):
            records.append(
                {
                    "class": label,
                    "precision": values.get("precision"),
                    "recall": values.get("recall"),
                    "f1_score": values.get("f1-score"),
                    "support": values.get("support"),
                }
            )
        else:
            records.append({"class": label, "accuracy": values})
    return pd.DataFrame(records)
