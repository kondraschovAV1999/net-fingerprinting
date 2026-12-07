"""Filtering helpers to reduce the data entering a classification run."""

from __future__ import annotations

from typing import Optional

import pandas as pd


def filter_applications(
    pkt_df: pd.DataFrame, applications: Optional[list[str]]
) -> pd.DataFrame:
    """Keep only rows whose ``application`` is in ``applications``.

    Matching is case-insensitive and ignores surrounding whitespace. ``None`` or
    an empty list keeps all rows.
    """
    if not applications:
        return pkt_df
    wanted = {a.strip().lower() for a in applications}
    return pkt_df[
        pkt_df["application"].astype(str).str.strip().str.lower().isin(wanted)
    ].copy()


def filter_datasets(
    pkt_df: pd.DataFrame, datasets: Optional[list[str]]
) -> pd.DataFrame:
    """Keep only rows whose ``dataset_name`` is in ``datasets``.

    ``None`` or an empty list keeps all rows.
    """
    if not datasets:
        return pkt_df
    wanted = {d.strip() for d in datasets}
    return pkt_df[pkt_df["dataset_name"].astype(str).str.strip().isin(wanted)].copy()


def relabel_unknown(
    pkt_df: pd.DataFrame, unknown_apps: Optional[list[str]]
) -> pd.DataFrame:
    """Relabel rows whose ``application`` is in ``unknown_apps`` to "unknown".

    ``None`` or an empty list leaves the data unchanged.
    """
    if not unknown_apps:
        return pkt_df
    wanted = {a.strip().lower() for a in unknown_apps}
    pkt_df = pkt_df.copy()
    mask = pkt_df["application"].astype(str).str.strip().str.lower().isin(wanted)
    pkt_df.loc[mask, "application"] = "unknown"
    return pkt_df


def cap_pcaps_per_app(
    pkt_df: pd.DataFrame, max_pcaps_per_app: Optional[int]
) -> pd.DataFrame:
    """Keep only the oldest ``max_pcaps_per_app`` pcaps per application.

    PCAPs are ordered by ``capture_timestamp`` within each application. ``None``
    keeps all pcaps.
    """
    if max_pcaps_per_app is None:
        return pkt_df

    pcap_info = (
        pkt_df[["application", "file_source", "capture_timestamp"]]
        .drop_duplicates(subset="file_source")
        .sort_values("capture_timestamp", kind="stable")
    )
    kept = pcap_info.groupby("application", sort=False).head(max_pcaps_per_app)
    return pkt_df[pkt_df["file_source"].isin(kept["file_source"])].copy()


def keep_unknown_in_mixed_sessions(pkt_df: pd.DataFrame) -> pd.DataFrame:
    """Drop unknown flows from sessions that contain no known app.

    Open-world rejection is only meaningful when the "unknown" apps interleave
    with known apps in the same capture session; otherwise unknown flows sit in
    their own sessions and are trivially separable. Requires a ``session``
    column and ``application == "unknown"`` for the relabeled apps. Returns the
    input unchanged if either is absent.
    """
    if "session" not in pkt_df.columns:
        return pkt_df
    unknown = pkt_df["application"].astype(str).eq("unknown")
    if not unknown.any():
        return pkt_df
    sessions_with_known = set(pkt_df.loc[~unknown, "session"].dropna())
    drop = unknown & ~pkt_df["session"].isin(sessions_with_known)
    return pkt_df[~drop].copy()
