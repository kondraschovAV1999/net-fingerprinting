"""Fetch MLflow run metrics for comparison."""

from __future__ import annotations

import logging

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

logger = logging.getLogger(__name__)


def fetch_runs(
    tracking_uri: str,
    experiment_name: str,
    run_names: list[str],
    metrics: list[str],
) -> pd.DataFrame:
    """Return a DataFrame of model names + metric values for the given run names."""
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()

    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"No experiment named {experiment_name!r}")

    rows: list[dict] = []
    for name in run_names:
        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string=f"attributes.run_name = '{name}'",
        )
        if not runs:
            logger.warning("Skipping run %s: not found", name)
            continue
        if len(runs) > 1:
            logger.warning("Multiple runs named %s; using the first match", name)

        run = runs[0]
        full_name = run.info.run_name or name
        row: dict = {"model": full_name.split("-")[0]}
        for metric in metrics:
            value = run.data.metrics.get(metric)
            if value is None:
                logger.warning("Run %s missing metric %s", name, metric)
            row[metric] = float(value) if value is not None else None
        rows.append(row)

    df = pd.DataFrame(rows, columns=["model", *metrics])
    duplicated = df["model"][df["model"].duplicated()].unique().tolist()
    if duplicated:
        raise ValueError(f"Duplicate model names after stripping hash: {duplicated}")
    return df
