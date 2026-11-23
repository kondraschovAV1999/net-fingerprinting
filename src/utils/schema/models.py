"""Config dataclasses for the model stage."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ModelSpec:
    name: str
    params: dict[str, Any] = field(default_factory=dict)
