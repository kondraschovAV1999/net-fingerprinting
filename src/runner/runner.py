"""Abstract runner + shared MLflow/logging helpers."""

from __future__ import annotations

import functools
import hashlib
import json
import logging
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, fields, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import mlflow
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import confusion_matrix

from evaluation.composition import composition_metrics, composition_report
from evaluation.metrics import (
    confusion_matrix_dataframe,
    full_report,
    report_to_dataframe,
)
from tracking.experiment import _enable_autolog

logger = logging.getLogger(__name__)


@dataclass
class RunResult:
    metrics: pd.DataFrame
    y_true: list
    y_pred: list
    # Row positions in FlowData of the pooled test predictions (aligned with
    # y_true/y_pred); None if the runner cannot map predictions back to flows.
    # NN predicts per window of flows from one pcap: its first flow's position.
    test_index: Optional[np.ndarray] = None


def extract_objective(result: RunResult, metric: str = "macro_f1") -> float:
    """Return the scalar objective to optimize from a run's metrics.

    CV results carry a ``fold == "mean"`` row; holdout results carry a
    ``split == "val"`` row. Both carry the same metric columns.
    """
    m = result.metrics
    row = m[m["fold"] == "mean"] if "fold" in m.columns else m[m["split"] == "val"]
    return float(row[metric].iloc[0])


def _flatten_config(config) -> dict[str, str]:
    """Flatten a config dataclass into dot-notation string params for MLflow."""

    def walk(prefix: str, obj, out: dict[str, str]) -> None:
        if is_dataclass(obj):
            for f in fields(obj):
                walk(
                    f"{prefix}.{f.name}" if prefix else f.name,
                    getattr(obj, f.name),
                    out,
                )
        elif isinstance(obj, dict):
            for k, v in obj.items():
                walk(f"{prefix}.{k}" if prefix else str(k), v, out)
        elif isinstance(obj, (list, tuple)):
            out[prefix] = str(list(obj))
        else:
            out[prefix] = "" if obj is None else str(obj)

    out: dict[str, str] = {}
    walk("", config, out)
    return out


def _config_sig(config) -> str:
    """8-char deterministic hash of the flattened config (run-name suffix)."""
    payload = json.dumps(sorted(_flatten_config(config).items()))
    return hashlib.md5(payload.encode()).hexdigest()[:8]


def mlflow_run(method):
    """Wrap a runner's ``run`` with the MLflow lifecycle + shared logging."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        cfg = self.config
        mlflow.set_tracking_uri(cfg.tracking_uri)
        _enable_autolog(cfg.autolog)
        mlflow.set_experiment(cfg.experiment_name)
        run_name = f"{self.model_name}-{_config_sig(cfg)}"
        mlflow.start_run(run_name=run_name)
        try:
            self._log_standard_params()
            result = method(self, *args, **kwargs)
            self._log_confusion_matrix(result.y_true, result.y_pred)
            self._log_composition(args[0] if args else kwargs["data"], result)
            self._write_metadata(result)
            return result
        finally:
            mlflow.end_run()

    return wrapper


class Runner(ABC):
    MODEL_TYPE = "ML"
    FRAMEWORK = "ml"

    def __init__(self, config, model_factory) -> None:
        self.config = config
        self.model_factory = model_factory

    @property
    def model_name(self) -> str:
        return self.config.models.name

    def output_dir(self) -> Path:
        return Path(self.config.base_output_folder) / self.MODEL_TYPE / self.model_name

    @abstractmethod
    def run(self, data) -> RunResult:
        """Train + evaluate on provided data; return metrics + pooled labels."""

    def _log_standard_params(self) -> None:
        cfg = self.config
        mlflow.log_params(_flatten_config(cfg))
        mlflow.log_params({"framework": self.FRAMEWORK})
        ds = cfg.data_splitting
        if ds.datasets:
            dataset_label = ",".join(ds.datasets)
        elif ds.strategy == "leave_one_out":
            dataset_label = "leave_one_out"
        else:
            dataset_label = "all"
        mlflow.set_tags({"dataset": dataset_label, "framework": self.FRAMEWORK})
        cfg_json = json.loads(json.dumps(asdict(cfg), default=str))
        mlflow.log_dict(cfg_json, "config.json")

    def _log_confusion_matrix(self, y_true, y_pred) -> None:
        labels = sorted(set(y_true))
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        mlflow.log_figure(self._cm_figure(cm, labels), "confusion_matrix.png")
        csv_path = self.output_dir() / "confusion_matrix.csv"
        if csv_path.exists():
            mlflow.log_artifact(str(csv_path))

    def _log_composition(self, data, result: RunResult) -> None:
        """Break test results down by concurrent co-runner group (RQ4)."""
        comp = self.config.composition
        if not comp.enabled:
            return
        if result.test_index is None:
            logger.warning(
                "Composition analysis skipped: %s does not report test_index",
                type(self).__name__,
            )
            return
        report = composition_report(
            data.flow_meta.iloc[result.test_index],
            result.y_true,
            result.y_pred,
            comp.sessions,
            comp.app_groups,
            comp.default_group,
            self.config.zero_division,
        )
        out_dir = self.output_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, table in report.items():
            path = out_dir / f"composition_{name}.csv"
            table.to_csv(path, index=False)
            mlflow.log_artifact(str(path))
        mlflow.log_metrics(composition_metrics(report))
        logger.info(
            "Composition summary:\n%s", report["summary"].to_string(index=False)
        )

    @staticmethod
    def _cm_figure(cm, labels) -> Figure:
        n = len(labels)
        w = max(6.0, 4.0 + 0.5 * n)
        h = max(5.0, 4.0 + 0.45 * n)
        fig = Figure(figsize=(w, h))
        ax = fig.add_subplot(111)
        im = ax.imshow(cm, cmap="Blues")
        fig.colorbar(im, ax=ax)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title("Confusion matrix")
        fig.tight_layout()
        return fig

    def _save_reports(self, y_true, y_pred, out_dir: Path) -> None:
        report_to_dataframe(
            full_report(y_true, y_pred, zero_division=self.config.zero_division)
        ).to_csv(out_dir / "classification_report.csv", index=False)
        confusion_matrix_dataframe(y_true, y_pred).to_csv(
            out_dir / "confusion_matrix.csv"
        )

    def _write_metadata(self, result: RunResult) -> None:
        out_dir = self.output_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        active = mlflow.active_run()
        metadata = {
            "mlflow_run_id": active.info.run_id if active else None,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "config": asdict(self.config),
            "results": result.metrics.to_dict(orient="records"),
        }
        (out_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2, default=str), encoding="utf-8"
        )
        logger.info("Wrote metadata -> %s", out_dir / "metadata.json")
