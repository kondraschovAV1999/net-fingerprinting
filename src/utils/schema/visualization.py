"""Visualization config for comparing MLflow run metrics."""

from dataclasses import dataclass, field


@dataclass
class VisualizationConfig:
    tracking_uri: str = "sqlite:///mlflow.db"
    experiment_name: str = "net-fingerprinting"
    run_ids: list[str] = field(default_factory=list)
    metrics: list[str] = field(default_factory=list)
    base_output_dir: str = "output"
