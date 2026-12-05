"""MLflow experiment tracking and per-run JSON metadata."""

from __future__ import annotations

import logging

import mlflow

logger = logging.getLogger(__name__)

AUTOLOG_FLAVORS = ("sklearn", "xgboost", "lightgbm", "pytorch", "tensorflow")


def _enable_autolog(flavor: str) -> None:
    """Enable MLflow autologging for the requested framework flavor.

    ``pytorch`` also covers PyTorch Lightning. ``all`` enables global autolog.
    """
    if flavor in ("none", "off", ""):
        return

    if flavor == "all":
        mlflow.autolog()
        return
    if flavor not in AUTOLOG_FLAVORS:
        raise ValueError(
            f"Unknown autolog flavor {flavor!r}; expected one of "
            f"{sorted(AUTOLOG_FLAVORS)} or 'all'"
        )
    try:
        module = getattr(mlflow, flavor)
        module.autolog()
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError(
            f"Autolog flavor {flavor!r} requires its framework to be installed: {exc}"
        ) from exc
