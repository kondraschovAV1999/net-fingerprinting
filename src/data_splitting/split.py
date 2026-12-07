from __future__ import annotations

import logging
import math
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

logger = logging.getLogger(__name__)


def split_by_dataset(
    flow_meta: pd.DataFrame,
    train_datasets: Optional[list[str]],
    test_datasets: Optional[list[str]],
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(train_idx, test_idx)`` by ``dataset_name`` membership.

    ``test_datasets`` lists the datasets held out for testing. ``train_datasets``
    restricts training to those datasets; ``None``/empty means "everything not in
    the test set". Flows from datasets in neither list are excluded.
    """
    if "dataset_name" not in flow_meta.columns:
        raise ValueError("split_by_dataset requires a 'dataset_name' column")
    dataset = flow_meta["dataset_name"]
    if not test_datasets and not train_datasets:
        raise ValueError(
            "fixed-direction split requires train_datasets or test_datasets"
        )
    if test_datasets:
        test_mask = dataset.isin(test_datasets).to_numpy()
    else:
        test_mask = ~dataset.isin(train_datasets).to_numpy()
    if train_datasets:
        train_mask = dataset.isin(train_datasets).to_numpy()
    else:
        train_mask = ~test_mask
    return np.where(train_mask & ~test_mask)[0], np.where(test_mask)[0]


def leave_one_dataset_out(
    flow_meta: pd.DataFrame,
    groups: dict[str, list[str]],
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Return one ``(name, train_idx, test_idx)`` fold per dataset group.

    Each fold holds out the group's datasets for testing and trains on everything
    else. Groups with no flows present in the data are skipped (warning). At least
    two non-empty groups are required.
    """
    if "dataset_name" not in flow_meta.columns:
        raise ValueError("leave_one_dataset_out requires a 'dataset_name' column")
    if not groups:
        raise ValueError("groups must be a non-empty dict {name: [datasets]}")

    dataset = flow_meta["dataset_name"]
    folds: list[tuple[str, np.ndarray, np.ndarray]] = []
    for name, dsets in groups.items():
        test_mask = dataset.isin(dsets).to_numpy()
        if not test_mask.any():
            logger.warning("LODO group %r has no flows in data; skipping", name)
            continue
        folds.append((name, np.where(~test_mask)[0], np.where(test_mask)[0]))
    if len(folds) < 2:
        raise ValueError(
            f"leave_one_dataset_out needs >= 2 non-empty groups, got {len(folds)}"
        )
    return folds


def _split_pcaps(pcaps: np.ndarray, test_size: float) -> tuple[np.ndarray, np.ndarray]:
    """Chronological split of an already time-sorted array of pcap ids.

    Groups with fewer than 2 PCAPs cannot be split into both train and test
    and are dropped (returns two empty arrays).
    """
    n = len(pcaps)
    if n < 2:
        return pcaps[:0], pcaps[:0]
    n_test = min(n - 1, max(1, math.ceil(n * test_size)))
    return pcaps[:-n_test], pcaps[-n_test:]


def split_by_pcap(
    flow_meta: pd.DataFrame,
    test_size: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(train_idx, test_idx)`` positional indices into ``flow_meta``.

    ``flow_meta`` must have columns ``file_source``, ``application`` and
    ``capture_timestamp``. Splitting is chronological within each
    ``application`` group. Groups with fewer than 2 PCAPs are dropped.
    """
    required = {"file_source", "application", "capture_timestamp"}
    missing = required - set(flow_meta.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if not (0.0 < test_size < 1.0):
        raise ValueError("test_size must be a fraction in (0, 1)")

    group_cols = ["application"]
    pcap_cols = ["file_source", "application", "capture_timestamp"]

    pcap_df = flow_meta[pcap_cols].drop_duplicates(subset="file_source")

    split_of: dict[str, str] = {}
    for group_key, sub in pcap_df.groupby(group_cols, sort=False):
        sub = sub.sort_values(["capture_timestamp", "file_source"], kind="stable")
        pcaps = sub["file_source"].to_numpy()
        train, test = _split_pcaps(pcaps, test_size)

        if len(train) == 0 and len(test) == 0:
            logger.warning(
                "Dropping group %s: only %d PCAP(s) available", group_key, len(pcaps)
            )
            for pcap in pcaps:
                split_of[pcap] = "drop"
            continue

        for pcap in train:
            split_of[pcap] = "train"
        for pcap in test:
            split_of[pcap] = "test"

    split = flow_meta["file_source"].map(split_of)
    if split.isna().any():
        raise RuntimeError("Some flows have no pcap split assignment.")

    split_arr = split.to_numpy()
    return (
        np.where(split_arr == "train")[0],
        np.where(split_arr == "test")[0],
    )


def min_pcaps_per_app(flow_meta: pd.DataFrame) -> int:
    """Return the smallest number of pcaps across applications."""
    required = {"file_source", "application"}
    missing = required - set(flow_meta.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    group_cols = ["application"]
    pcap_cols = ["file_source", "application"]

    counts = (
        flow_meta[pcap_cols]
        .drop_duplicates(subset="file_source")
        .groupby(group_cols, sort=False)["file_source"]
        .nunique()
    )
    if counts.empty:
        raise ValueError("No applications present in flow_meta")
    return int(counts.min())


def cross_validate_by_pcap(
    flow_meta: pd.DataFrame,
    n_folds: int,
    seed: int = 42,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """Return one ``(name, train_idx, test_idx)`` triple per CV fold.

    Uses ``StratifiedGroupKFold`` with ``file_source`` as the group (so whole
    pcaps stay together) and ``application`` as the stratification target.
    ``n_folds`` must not exceed the smallest per-application pcap count.
    """
    required = {"file_source", "application"}
    missing = required - set(flow_meta.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if not isinstance(n_folds, int) or n_folds < 2:
        raise ValueError("n_folds must be an integer >= 2")

    smallest = min_pcaps_per_app(flow_meta)
    if n_folds > smallest:
        raise ValueError(
            f"n_folds={n_folds} exceeds the smallest per-application pcap count "
            f"({smallest})"
        )

    pcap_cols = ["file_source", "application"]
    stratify_cols = ["application"]

    pcap_df = flow_meta[pcap_cols].drop_duplicates(subset="file_source")
    pcap_ids = pcap_df["file_source"].to_numpy()
    stratify = pcap_df[stratify_cols].agg("::".join, axis=1).to_numpy()

    flow_src = flow_meta["file_source"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    folds: list[tuple[str, np.ndarray, np.ndarray]] = []
    for _train_pos, test_pos in sgkf.split(pcap_ids, stratify, groups=pcap_ids):
        test_pcaps = set(pcap_ids[test_pos])
        is_test = np.isin(flow_src, list(test_pcaps))
        folds.append((str(len(folds)), np.where(~is_test)[0], np.where(is_test)[0]))
    return folds


def split_open_world(
    flow_meta: pd.DataFrame,
    test_size: float = 0.15,
    val_size: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(train_idx, val_idx, test_idx)`` for open-world evaluation.

    Known apps (``application != "unknown"``) are split chronologically per app
    into train/val/test. Unknown flows are split evenly (50/50) between val and
    test, chronologically (never train), so rejection is tuned on val and
    reported on a comparable test set.
    """
    required = {"file_source", "application", "capture_timestamp"}
    missing = required - set(flow_meta.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    meta = flow_meta.reset_index(drop=True)
    unknown_mask = (meta["application"] == "unknown").to_numpy()
    known_pos = np.where(~unknown_mask)[0]
    unknown_pos = np.where(unknown_mask)[0]

    # Known apps: chronological train/val/test (nested pcap split).
    known = meta[~unknown_mask]
    trainval_rel, test_known_rel = split_by_pcap(known, test_size)
    trainval_idx = known_pos[trainval_rel]
    test_known_idx = known_pos[test_known_rel]

    trainval_meta = meta.iloc[trainval_idx].reset_index(drop=True)
    train_rel, val_known_rel = split_by_pcap(trainval_meta, val_size)
    train_idx = trainval_idx[train_rel]
    val_known_idx = trainval_idx[val_known_rel]

    # Unknown: split evenly (50/50) between val and test, chronological (newest
    # -> test), so rejection is measured on comparable unknown sets in both.
    unknown = meta[unknown_mask]
    val_unknown_rel, test_unknown_rel = split_by_pcap(unknown, 0.5)
    val_unknown_idx = unknown_pos[val_unknown_rel]
    test_unknown_idx = unknown_pos[test_unknown_rel]

    val_idx = np.concatenate([val_known_idx, val_unknown_idx])
    test_idx = np.concatenate([test_known_idx, test_unknown_idx])
    return train_idx, val_idx, test_idx
