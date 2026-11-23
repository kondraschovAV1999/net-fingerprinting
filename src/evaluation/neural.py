"""Post-training evaluation helpers for neural (Lightning) sequence models."""

from __future__ import annotations

import torch
from matplotlib.figure import Figure
from sklearn.metrics import confusion_matrix

from evaluation.metrics import compute_metrics


def _model_device(model) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def collect_predictions(model, dataloader, label_encoder):
    """Run ``model`` over ``dataloader``; return decoded (y_true, y_pred)."""
    device = _model_device(model)
    model.eval()
    y_true: list[str] = []
    y_pred: list[str] = []
    with torch.no_grad():
        for x, y in dataloader:
            logits = model(x.to(device))
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            y_pred.extend(label_encoder.inverse_transform(preds))
            y_true.extend(label_encoder.inverse_transform(y.cpu().numpy()))
    return y_true, y_pred


def evaluate_splits(model_name, model, datamodule, zero_division=0):
    """Compute ML-parity metrics for val and test; return rows + test labels."""
    rows: list[dict] = []
    yt_test: list[str] = []
    yp_test: list[str] = []
    for split, dl in (
        ("val", datamodule.val_dataloader()),
        ("test", datamodule.test_dataloader()),
    ):
        y_true, y_pred = collect_predictions(model, dl, datamodule.label_encoder)
        metrics = compute_metrics(y_true, y_pred, zero_division=zero_division)
        rows.append({"model": model_name, "split": split, **metrics})
        if split == "test":
            yt_test, yp_test = y_true, y_pred
    return rows, yt_test, yp_test


def confusion_matrix_figure(y_true, y_pred) -> Figure:
    """Render a confusion matrix figure for MLflow."""
    labels = sorted(set(y_true))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig = Figure(figsize=(6, 5))
    ax = fig.add_subplot(111)
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix")
    return fig
