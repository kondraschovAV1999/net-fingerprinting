"""Config dataclass for the data-splitting stage."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DataSplittingConfig:
    datasets: Optional[list[str]] = None
    strategy: str = "default"
    test_size: float = 0.15
    val_size: float = 0.15
    n_folds: Optional[int] = None
    seed: int = 42
    loo_groups: dict[str, list[str]] = field(
        default_factory=lambda: {
            "Qom": ["Qom"],
            "Tehran": ["Tehran_1", "Tehran_2"],
            "Iraq": ["Iraq"],
        }
    )
    train_datasets: Optional[list[str]] = None
    test_datasets: Optional[list[str]] = None
