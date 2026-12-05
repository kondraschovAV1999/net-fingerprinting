"""Fetch MLflow run metrics for comparison."""

from __future__ import annotations

import logging

import mlflow
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

logger = logging.getLogger(__name__)


def fetch_runs(
    tracking_uri: str, run_ids: list[str], metrics: list[str]
) -> pd.DataFrame:
    """Return a DataFrame of run names + metric values for the given run IDs."""
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()

    rows: list[dict] = []
    for run_id in run_ids:
        try:
            run = client.get_run(run_id)
        except MlflowException as exc:
            logger.warning("Skipping run %s: %s", run_id, exc)
            continue

        name = run.info.run_name or run_id
        row: dict = {"run_name": name, "run_id": run_id}
        for metric in metrics:
            value = run.data.metrics.get(metric)
            if value is None:
                logger.warning("Run %s missing metric %s", name, metric)
            row[metric] = float(value) if value is not None else None
        rows.append(row)

    return pd.DataFrame(rows, columns=["run_name", "run_id", *metrics])
