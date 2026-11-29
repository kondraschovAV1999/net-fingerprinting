"""Group evaluation results by the network bandwidth measured for each capture session.

Every pcap filename records the download and upload speed (Mbps) that Speedtest measured just
before the session, e.g. ``1723117813_Duolingo_22.66-12.56.pcap``. All apps in a session share it.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from evaluation.metrics import evaluate_metrics
from utils.schema.parsing import DEFAULT_FILENAME_PATTERN

SPEED_EDGES = (10.0, 20.0)  # download Mbps: < 10, 10-20, >= 20


def link_speeds(file_source: pd.Series) -> pd.DataFrame:
    """``download_speed`` and ``upload_speed`` (Mbps) from each pcap filename, aligned with ``file_source``.

    Uses the data-loading filename pattern. Filenames without a speed, e.g. the early Tehran 1
    sessions (``1714039150_Duolingo_.pcap``), give NaN.
    """
    speeds = pd.Series(file_source).str.extract(DEFAULT_FILENAME_PATTERN)
    return speeds[["download_speed", "upload_speed"]].astype(float)


def speed_brackets(speed_mbps: pd.Series | Sequence[float], edges: Sequence[float] = SPEED_EDGES) -> pd.Series:
    """Bracket of each speed: ``'<10 Mbps'``, ``'10-20 Mbps'`` and ``'>=20 Mbps'`` for the default edges.

    A bracket includes its lower edge. Returns an ordered categorical Series (slowest bracket
    first) aligned with ``speed_mbps``; missing speeds stay NaN.
    """
    edges = [float(e) for e in edges]
    if not edges or np.any(np.diff(edges) <= 0):
        raise ValueError(f"edges must be a non-empty increasing sequence, got {edges}")
    labels = ([f"<{edges[0]:g} Mbps"]
              + [f"{lo:g}-{hi:g} Mbps" for lo, hi in zip(edges, edges[1:])]
              + [f">={edges[-1]:g} Mbps"])
    return pd.cut(pd.Series(speed_mbps, dtype=float), [-np.inf, *edges, np.inf], right=False,
                  labels=labels).rename("bracket")


def metrics_by_group(
    y_true: Sequence | np.ndarray,
    y_pred: Sequence | np.ndarray,
    groups: pd.Series | Sequence,
    class_names: Sequence[str],
    pcaps: Sequence[str] | None = None,
) -> pd.DataFrame:
    """``evaluate_metrics`` on the flows of each group, e.g. each speed bracket.

    Args:
        y_true: Integer class per flow.
        y_pred: Predicted class per flow; ``-1`` (FOAP's "unknown") counts as wrong.
        groups: Group per flow, e.g. from ``speed_brackets``. Flows whose group is NaN are left out.
        class_names: ``class_names[i]`` names class ``i``.
        pcaps: Optional pcap per flow, to count the pcaps in each group.

    Returns:
        One row per group, in category order for a categorical ``groups`` and sorted otherwise, with
        ``flows``, ``pcaps`` (if given), ``accuracy``, ``precision_macro``, ``recall_macro``,
        ``f1_macro`` and one ``f1_<class>`` column per class.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    groups = pd.Series(groups).reset_index(drop=True)
    rows = {}
    for name, members in groups.groupby(groups, observed=True, sort=True):
        idx = members.index.to_numpy()
        m = evaluate_metrics(y_true=y_true[idx], y_pred=y_pred[idx], class_names=class_names)
        rows[name] = {"flows": len(idx)}
        if pcaps is not None:
            rows[name]["pcaps"] = pd.Series(np.asarray(pcaps)[idx]).nunique()
        rows[name].update({k: m[k] for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro")})
        rows[name].update({f"f1_{app}": f1 for app, f1 in m["per_class"]["f1"].items()})
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis(groups.name)
