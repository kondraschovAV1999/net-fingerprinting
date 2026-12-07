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


def fetch_runs_by_tag(
    tracking_uri: str,
    experiment_name: str,
    tag: str,
    metrics: list[str],
) -> pd.DataFrame:
    """Return a DataFrame of runs matching an MLflow tag (``key=value``).

    Each row is one run: ``run_name`` (full), ``model`` (prefix before ``-``),
    ``label`` (model name when unique, otherwise the full run name) and the
    requested metric columns.
    """
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()

    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"No experiment named {experiment_name!r}")

    key, sep, value = tag.partition("=")
    key, value = key.strip(), value.strip()
    if not key or not value:
        raise ValueError(f"tag must be 'key=value', got {tag!r}")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"tags.{key} = '{value}'",
    )
    if not runs:
        raise ValueError(
            f"No runs matching tag {tag!r} in experiment {experiment_name!r}"
        )

    rows: list[dict] = []
    for run in runs:
        full_name = run.info.run_name or run.info.run_id
        row: dict = {"run_name": full_name, "model": full_name.split("-")[0]}
        for metric in metrics:
            val = run.data.metrics.get(metric)
            row[metric] = float(val) if val is not None else None
        rows.append(row)

    df = pd.DataFrame(rows, columns=["run_name", "model", *metrics])
    if df.empty:
        return df
    # Label bars by model name when unambiguous, otherwise by the full run name.
    df["label"] = df["model"] if df["model"].is_unique else df["run_name"]
    return df
