"""Visualization pipeline: validate config, fetch metrics, emit PDFs."""

from __future__ import annotations

from pathlib import Path

from utils.schema.visualization import VisualizationConfig
from visualization.mlflow_data import fetch_runs
from visualization.plots import bar_chart


def run(config: VisualizationConfig) -> list[Path]:
    """Fetch metrics for the configured runs and write one PDF per metric."""
    if not config.run_names:
        raise ValueError("run_names must not be empty")
    if not config.metrics:
        raise ValueError("metrics must not be empty")

    df = fetch_runs(
        config.tracking_uri, config.experiment_name, config.run_names, config.metrics
    )

    out_dir = Path(config.base_output_dir) / config.experiment_name / "figures"
    written: list[Path] = []
    for metric in config.metrics:
        if metric not in df.columns:
            raise ValueError(f"No runs have metric {metric!r}")
        written.append(bar_chart(df, metric, out_dir / f"{metric}.pdf"))
    return written
