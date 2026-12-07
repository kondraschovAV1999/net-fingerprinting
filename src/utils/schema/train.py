"""Top-level config for a training run."""

from dataclasses import dataclass, field
from typing import Optional

from utils.schema.composition import CompositionConfig
from utils.schema.data_splitting import DataSplittingConfig
from utils.schema.models import ModelSpec
from utils.schema.preprocessing import PreprocessingConfig


@dataclass
class TrainConfig:
    models: ModelSpec = field(default_factory=lambda: ModelSpec(name="random_forest"))
    data_splitting: DataSplittingConfig = field(default_factory=DataSplittingConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    composition: CompositionConfig = field(default_factory=CompositionConfig)
    zero_division: int = 0
    applications: Optional[list[str]] = None
    unknown_applications: Optional[list[str]] = None
    unknown_same_session: bool = False
    max_pcaps_per_app: Optional[int] = None
    combined_csv: str = "data/processed/combined.csv"
    base_output_folder: str = "output"
    tracking_uri: str = "sqlite:///mlflow.db"
    experiment_name: str = "net-fingerprinting"
    autolog: str = "sklearn"
    objective: str = "macro_f1"
    filtering: bool = True
