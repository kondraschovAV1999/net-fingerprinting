"""Config dataclasses for the concurrent-composition analysis (RQ4)."""

from dataclasses import dataclass, field


@dataclass
class SessionSpec:
    dataset: str
    capture_timestamp: int
    apps: list[str] = field(default_factory=list)


@dataclass
class CompositionConfig:
    enabled: bool = False
    app_groups: dict[str, list[str]] = field(default_factory=dict)
    default_group: str = "other"
    sessions: dict[str, SessionSpec] = field(default_factory=dict)
