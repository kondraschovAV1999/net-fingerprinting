"""Top-level config for a neural-network training run."""

from dataclasses import dataclass, field
from typing import Any, Optional

from utils.schema.composition import CompositionConfig
from utils.schema.data_splitting import DataSplittingConfig
from utils.schema.models import ModelSpec
from utils.schema.preprocessing import PreprocessingConfig


@dataclass
class NNTrainConfig:
    models: ModelSpec = field(default_factory=lambda: ModelSpec(name="cnn1d"))
    data_splitting: DataSplittingConfig = field(default_factory=DataSplittingConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    composition: CompositionConfig = field(default_factory=CompositionConfig)
    applications: Optional[list[str]] = None
    unknown_applications: Optional[list[str]] = None
    unknown_same_session: bool = False
    seq_len: int = 64
    stride_pct: int = 50
    val_size: float = 0.15
    batch_size: int = 32
    epochs: int = 20
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    num_workers: int = 0
    zero_division: int = 0
    accelerator: str = "gpu"
    devices: Any = "auto"
    combined_csv: str = "data/processed/combined.csv"
    base_output_folder: str = "output"
    tracking_uri: str = "sqlite:///mlflow.db"
    experiment_name: str = "net-fingerprinting"
    autolog: str = "pytorch"
    objective: str = "macro_f1"
