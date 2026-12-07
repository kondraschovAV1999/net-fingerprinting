"""Visualization config for comparing MLflow run metrics."""

from dataclasses import dataclass, field


@dataclass
class VisualizationConfig:
    tracking_uri: str = "sqlite:///mlflow.db"
    experiment_name: str = "net-fingerprinting"
    run_names: list[str] = field(default_factory=list)
    tag: str = ""  # MLflow tag filter, e.g. "framework=foap" or "dataset=Qom"
    metrics: list[str] = field(default_factory=list)
    base_output_dir: str = "output"
