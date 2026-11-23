"""Device (accelerator) resolution with GPU auto-fallback."""

from __future__ import annotations

import logging
from typing import Any

import torch

logger = logging.getLogger(__name__)


def resolve_accelerator(accelerator: str, devices: Any) -> tuple[str, Any]:
    """Resolve a Lightning accelerator/devices pair.

    ``gpu`` uses CUDA when available and falls back to a single CPU with a
    warning otherwise. ``cpu`` forces CPU. ``auto`` is passed through.
    """
    if accelerator == "cpu":
        return "cpu", 1
    if accelerator == "auto":
        return "auto", devices
    if accelerator == "gpu":
        if torch.cuda.is_available():
            resolved = torch.cuda.device_count() if devices == "auto" else devices
            return "gpu", resolved
        logger.warning("GPU requested but CUDA unavailable; falling back to CPU")
        return "cpu", 1
    raise ValueError(f"Unknown accelerator {accelerator!r}")
