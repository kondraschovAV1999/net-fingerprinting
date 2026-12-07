"""Load a combined packet CSV into flow-level features + metadata."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path

import pandas as pd

from data.flow_data import FlowData
from data_splitting.filter import (
    cap_pcaps_per_app,
    filter_applications,
    filter_datasets,
    keep_unknown_in_mixed_sessions,
    relabel_unknown,
)
from preprocessing.feature_extraction import make_extractor, prepare_packet_dataframe

logger = logging.getLogger(__name__)

_FLOW_CACHE_SUBDIR = "flow_cache"
_COMPLETE_MARKER = "_complete"


def _flow_cache_dir(config) -> Path:
    """Directory holding all flow-feature caches (siblings of ``combined_csv``)."""
    return Path(config.combined_csv).parent / _FLOW_CACHE_SUBDIR


def _flow_cache_key(config) -> str:
    """Deterministic key over every input that affects the extracted features."""
    combined = Path(config.combined_csv)
    stat = combined.stat()
    payload = {
        "combined_csv": str(combined),
        "size": stat.st_size,
        "mtime": stat.st_mtime,
        "applications": sorted(config.applications) if config.applications else None,
        "unknown_applications": sorted(getattr(config, "unknown_applications", None))
        if getattr(config, "unknown_applications", None)
        else None,
        "datasets": sorted(config.data_splitting.datasets)
        if config.data_splitting.datasets
        else None,
        "max_pcaps_per_app": getattr(config, "max_pcaps_per_app", None),
        "feature_config": config.preprocessing.feature_config,
        "rate_interval": config.preprocessing.rate_interval,
        "interactive_bins": config.preprocessing.interactive_bins,
    }
    raw = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.md5(raw.encode()).hexdigest()[:16]


def _read_flow_cache(key_dir: Path) -> FlowData | None:
    """Return cached :class:`FlowData`, or ``None`` if absent/incomplete/corrupt."""
    if not (key_dir / _COMPLETE_MARKER).exists():
        return None
    try:
        X = pd.read_parquet(key_dir / "X.parquet").set_index("flow_id")
        flow_meta = pd.read_parquet(key_dir / "flow_meta.parquet").set_index("flow_id")
    except Exception as exc:  # noqa: BLE001 - fall back to recompute
        logger.warning("Ignoring unreadable flow cache %s: %s", key_dir, exc)
        return None
    return FlowData(X=X, y=flow_meta["application"], flow_meta=flow_meta)


def _write_flow_cache(key_dir: Path, X: pd.DataFrame, flow_meta: pd.DataFrame) -> None:
    """Persist extracted features, writing a completion marker last.

    Each file is written to a ``.tmp`` sibling then atomically renamed, so
    concurrent workers (``hydra.sweeper.n_jobs > 1``) writing identical content
    cannot leave a partially-written cache visible to readers.
    """
    key_dir.mkdir(parents=True, exist_ok=True)
    for name, df in (("X.parquet", X), ("flow_meta.parquet", flow_meta)):
        tmp = key_dir / (name + ".tmp")
        df.reset_index().to_parquet(tmp)
        os.replace(tmp, key_dir / name)
    (key_dir / _COMPLETE_MARKER).touch()


def load_flow_data(config) -> FlowData:
    key_dir = _flow_cache_dir(config) / _flow_cache_key(config)
    cached = _read_flow_cache(key_dir)
    if cached is not None:
        logger.info("Loaded %d flows from cache", len(cached.y))
        return cached

    pkt_df = pd.read_csv(config.combined_csv)
    unknown = getattr(config, "unknown_applications", None)
    pkt_df = filter_applications(pkt_df, (config.applications or []) + (unknown or []))
    if unknown:
        pkt_df = relabel_unknown(pkt_df, unknown)
    pkt_df = cap_pcaps_per_app(pkt_df, getattr(config, "max_pcaps_per_app", None))
    ds = config.data_splitting
    if ds.datasets:
        pkt_df = filter_datasets(pkt_df, ds.datasets)

    # Capture session: pcaps captured together share a capture_timestamp within a
    # dataset. This groups flows into the mixed traces FOAP's bilevel model and
    # segmentation operate over (falls back gracefully when columns are absent).
    if "session" not in pkt_df.columns and "capture_timestamp" in pkt_df.columns:
        dataset = (
            pkt_df["dataset_name"].astype(str)
            if "dataset_name" in pkt_df.columns
            else "default"
        )
        pkt_df["session"] = (
            dataset + "|" + pkt_df["capture_timestamp"].astype(int).astype(str)
        )

    # Open-world: keep unknown-app flows only from sessions that also hold a
    # known app, so the rejection test sees genuinely interleaved traffic.
    if unknown and getattr(config, "unknown_same_session", False):
        pkt_df = keep_unknown_in_mixed_sessions(pkt_df)

    pkt_df = prepare_packet_dataframe(pkt_df)

    flow_start = pkt_df.groupby("flow_id")["time"].min()

    prep = config.preprocessing
    extractor = make_extractor(
        feature_config=prep.feature_config,
        rate_interval=prep.rate_interval,
        interactive_bins=prep.interactive_bins,
    )
    X = extractor.transform(pkt_df)
    flow_meta = extractor.flow_meta.copy()
    flow_meta["flow_start"] = flow_start

    logger.info("Loaded %d flows, %d features", len(X), X.shape[1])
    _write_flow_cache(key_dir, X, flow_meta)
    return FlowData(X=X, y=flow_meta["application"], flow_meta=flow_meta)
