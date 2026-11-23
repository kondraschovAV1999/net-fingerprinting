"""MLflow experiment tracking and per-run JSON metadata."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import confusion_matrix

from utils.schema.train import TrainConfig

logger = logging.getLogger(__name__)

AUTOLOG_FLAVORS = ("sklearn", "xgboost", "lightgbm", "pytorch", "tensorflow")


def _enable_autolog(flavor: str) -> None:
    """Enable MLflow autologging for the requested framework flavor.

    ``pytorch`` also covers PyTorch Lightning. ``all`` enables global autolog.
    """
    if flavor == "all":
        mlflow.autolog()
        return
    if flavor not in AUTOLOG_FLAVORS:
        raise ValueError(
            f"Unknown autolog flavor {flavor!r}; expected one of "
            f"{sorted(AUTOLOG_FLAVORS)} or 'all'"
        )
    try:
        module = getattr(mlflow, flavor)
        module.autolog()
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError(
            f"Autolog flavor {flavor!r} requires its framework to be installed: {exc}"
        ) from exc


class ExperimentTracker:
    """Wrap MLflow autolog + param/metric/confusion-matrix logging + metadata.json."""

    def __init__(self, config: TrainConfig, output_dir: Path) -> None:
        self.config = config
        self.output_dir = output_dir
        self.run_id: str | None = None

    def start(self) -> None:
        mlflow.set_tracking_uri(self.config.tracking_uri)
        _enable_autolog(self.config.autolog)
        mlflow.start_run(run_name=self.config.models.name)
        run = mlflow.active_run()
        self.run_id = run.info.run_id if run else None
        self._log_parameters()

    def _log_parameters(self) -> None:
        cfg = self.config
        ds = cfg.data_splitting
        apps = ",".join(cfg.applications) if cfg.applications else ""
        mlflow.log_params(
            {
                "dataset": cfg.dataset,
                "seed": str(ds.seed),
                "test_size": str(ds.test_size),
                "n_folds": "" if ds.n_folds is None else str(ds.n_folds),
                "model": cfg.models.name,
                "applications": apps,
                "framework": "ml",
            }
        )

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        mlflow.log_metrics(metrics, step=step)

    def log_confusion_matrix(self, y_true: Any, y_pred: Any) -> None:
        labels = sorted(set(y_true))
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        mlflow.log_figure(
            self._confusion_matrix_figure(cm, labels), "confusion_matrix.png"
        )
        csv_path = self.output_dir / "confusion_matrix.csv"
        if csv_path.exists():
            mlflow.log_artifact(str(csv_path))

    @staticmethod
    def _confusion_matrix_figure(cm: np.ndarray, labels: list[str]) -> Figure:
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

    def finish(self, resolved_cfg: dict[str, Any], results: list[dict]) -> None:
        mlflow.end_run()
        self.write_metadata(resolved_cfg, results)

    def write_metadata(self, resolved_cfg: dict[str, Any], results: list[dict]) -> None:
        metadata = {
            "mlflow_run_id": self.run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "config": resolved_cfg,
            "results": results,
        }
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / "metadata.json"
        path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
        logger.info("Wrote metadata -> %s", path)
