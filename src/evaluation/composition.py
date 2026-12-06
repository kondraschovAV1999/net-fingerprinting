"""Break down test performance by concurrent application composition (RQ4).

Each capture session ran several apps at once, each on its own phone sharing
one link. A test flow's *co-runners* are the other apps in its session. Flows
are grouped by whether a co-runner from each app group was present.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

_REQUIRED = ("file_source", "application", "dataset_name", "capture_timestamp")


def _norm(app: str) -> str:
    return str(app).strip().lower()


def _spec_field(spec: Any, name: str) -> Any:
    """Read a session field from a mapping or a ``SessionSpec`` dataclass."""
    return spec[name] if isinstance(spec, Mapping) else getattr(spec, name)


def build_group_lookup(
    app_groups: Mapping[str, Sequence[str]], default_group: str = "other"
) -> dict[str, str]:
    """Return ``{normalized app name: group}``.

    Matching is case-insensitive. Raises if an app is listed in two groups or a
    group is named ``default_group``.
    """
    lookup: dict[str, str] = {}
    for group, apps in app_groups.items():
        if group == default_group:
            raise ValueError(f"app group {group!r} clashes with default_group")
        for app in apps:
            key = _norm(app)
            if key in lookup and lookup[key] != group:
                raise ValueError(f"{app!r} is in both {lookup[key]!r} and {group!r}")
            lookup[key] = group
    return lookup


def session_context(
    flow_meta: pd.DataFrame,
    sessions: Mapping[str, Any],
    app_groups: Mapping[str, Sequence[str]],
    default_group: str = "other",
) -> pd.DataFrame:
    """Return the concurrent-session context of each flow.

    ``sessions`` maps a session name to ``{dataset, capture_timestamp, apps}``
    (a mapping or a ``SessionSpec``), where ``apps`` lists every app in the
    session (selected for training or not). Flows are matched on
    ``(dataset_name, capture_timestamp)``.

    The result is indexed like ``flow_meta`` and has the columns
    ``file_source``, ``application``, ``session``, ``app_group``, ``co_apps``,
    ``co_groups`` (sorted tuple of distinct co-runner groups) and
    ``composition`` (``"+"``-joined distinct groups of the whole session).
    Raises if a pcap has no roster entry or its app is not in its session.
    """
    missing = set(_REQUIRED) - set(flow_meta.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    lookup = build_group_lookup(app_groups, default_group)

    def group(app: str) -> str:
        return lookup.get(_norm(app), default_group)

    roster: dict[tuple[str, int], tuple[str, list[str]]] = {}
    for name, spec in sessions.items():
        key = (
            str(_spec_field(spec, "dataset")),
            int(_spec_field(spec, "capture_timestamp")),
        )
        if key in roster:
            raise ValueError(f"sessions {roster[key][0]!r} and {name!r} share {key}")
        roster[key] = (str(name), [str(a) for a in _spec_field(spec, "apps")])

    pcaps = flow_meta[list(_REQUIRED)].drop_duplicates(subset="file_source")
    unmatched: list[str] = []
    rows: dict[str, dict[str, Any]] = {}
    for pcap in pcaps.itertuples(index=False):
        key = (str(pcap.dataset_name), int(pcap.capture_timestamp))
        if key not in roster:
            unmatched.append(pcap.file_source)
            continue
        name, apps = roster[key]
        norm_apps = [_norm(a) for a in apps]
        if _norm(pcap.application) not in norm_apps:
            raise ValueError(
                f"{pcap.file_source}: {pcap.application!r} not in session {name} {apps}"
            )
        co_apps = list(apps)
        del co_apps[norm_apps.index(_norm(pcap.application))]
        rows[pcap.file_source] = {
            "session": name,
            "app_group": group(pcap.application),
            "co_apps": tuple(sorted(co_apps)),
            "co_groups": tuple(sorted({group(a) for a in co_apps})),
            "composition": "+".join(sorted({group(a) for a in apps})),
        }
    if unmatched:
        raise ValueError(f"No session roster entry for pcaps: {sorted(unmatched)}")

    per_pcap = pd.DataFrame.from_dict(rows, orient="index")
    context = per_pcap.loc[flow_meta["file_source"].to_numpy()]
    context.index = flow_meta.index
    context.insert(0, "file_source", flow_meta["file_source"].to_numpy())
    context.insert(1, "application", flow_meta["application"].to_numpy())
    return context


def _check_aligned(y_true: Any, y_pred: Any, context: pd.DataFrame):
    yt = np.asarray(y_true, dtype=object)
    yp = np.asarray(y_pred, dtype=object)
    if not (len(yt) == len(yp) == len(context)):
        raise ValueError(
            f"length mismatch: y_true={len(yt)} y_pred={len(yp)} context={len(context)}"
        )
    return yt, yp


def _corunner_groups(
    context: pd.DataFrame, groups: Optional[Sequence[str]]
) -> list[str]:
    if groups is not None:
        return list(groups)
    return sorted({g for gs in context["co_groups"] for g in gs})


def _has_group(context: pd.DataFrame, group: str) -> np.ndarray:
    return context["co_groups"].map(lambda gs: group in gs).to_numpy(dtype=bool)


def corunner_metrics(
    y_true: Any,
    y_pred: Any,
    context: pd.DataFrame,
    groups: Optional[Sequence[str]] = None,
    zero_division: int = 0,
) -> pd.DataFrame:
    """Pooled metrics for flows with / without a co-runner from each group.

    ``y_true``/``y_pred``/``context`` are aligned row by row. ``groups``
    defaults to every co-runner group present. Macro-F1 averages over the
    classes present in that subset's ``y_true``, so classes absent from the
    subset do not count as zero. Empty subsets get ``n_flows == 0`` and NaN
    metrics.
    """
    yt, yp = _check_aligned(y_true, y_pred, context)
    rows: list[dict[str, Any]] = []
    for group in _corunner_groups(context, groups):
        has = _has_group(context, group)
        for condition, mask in (("with", has), ("without", ~has)):
            sub = context[mask]
            row: dict[str, Any] = {
                "corunner_group": group,
                "condition": condition,
                "n_flows": int(mask.sum()),
                "n_pcaps": int(sub["file_source"].nunique()),
                "n_sessions": int(sub["session"].nunique()),
                "n_apps": int(sub["application"].nunique()),
                "accuracy": np.nan,
                "macro_f1": np.nan,
            }
            if mask.any():
                row["accuracy"] = float((yt[mask] == yp[mask]).mean())
                row["macro_f1"] = float(
                    f1_score(
                        yt[mask],
                        yp[mask],
                        labels=sorted(set(yt[mask])),
                        average="macro",
                        zero_division=zero_division,
                    )
                )
            rows.append(row)
    return pd.DataFrame(rows)


def within_app_delta(
    y_true: Any,
    y_pred: Any,
    context: pd.DataFrame,
    groups: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Per-app accuracy change when a co-runner group is present.

    Accuracy is computed per pcap (fraction of its flows predicted correctly)
    and averaged per app, so every pcap counts equally. For each co-runner
    group, only apps with pcaps both with and without it get a row:
    ``delta = acc_with - acc_without``.
    """
    yt, yp = _check_aligned(y_true, y_pred, context)
    pcap_acc = (
        context.assign(correct=(yt == yp))
        .groupby("file_source", sort=False)
        .agg(
            application=("application", "first"),
            co_groups=("co_groups", "first"),
            accuracy=("correct", "mean"),
        )
    )
    rows: list[dict[str, Any]] = []
    for group in _corunner_groups(context, groups):
        has = _has_group(pcap_acc, group)
        for app, sub in pcap_acc.groupby("application", sort=True):
            app_has = has[pcap_acc.index.get_indexer(sub.index)]
            if app_has.all() or not app_has.any():
                continue
            acc_with = float(sub["accuracy"][app_has].mean())
            acc_without = float(sub["accuracy"][~app_has].mean())
            rows.append(
                {
                    "corunner_group": group,
                    "application": app,
                    "n_pcaps_with": int(app_has.sum()),
                    "n_pcaps_without": int((~app_has).sum()),
                    "acc_with": acc_with,
                    "acc_without": acc_without,
                    "delta": acc_with - acc_without,
                }
            )
    columns = [
        "corunner_group",
        "application",
        "n_pcaps_with",
        "n_pcaps_without",
        "acc_with",
        "acc_without",
        "delta",
    ]
    return pd.DataFrame(rows, columns=columns)


def summarize_deltas(
    deltas: pd.DataFrame, groups: Optional[Sequence[str]] = None
) -> pd.DataFrame:
    """Mean / min / max per-app delta per co-runner group.

    ``groups`` fixes the row order and keeps groups with no comparable app
    (``n_apps == 0``, NaN stats).
    """
    if groups is None:
        groups = sorted(deltas["corunner_group"].unique())
    rows: list[dict[str, Any]] = []
    for group in groups:
        d = deltas.loc[deltas["corunner_group"] == group, "delta"]
        rows.append(
            {
                "corunner_group": group,
                "n_apps": int(len(d)),
                "mean_delta": float(d.mean()) if len(d) else np.nan,
                "min_delta": float(d.min()) if len(d) else np.nan,
                "max_delta": float(d.max()) if len(d) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def composition_report(
    flow_meta: pd.DataFrame,
    y_true: Any,
    y_pred: Any,
    sessions: Mapping[str, Any],
    app_groups: Mapping[str, Sequence[str]],
    default_group: str = "other",
    zero_division: int = 0,
) -> dict[str, pd.DataFrame]:
    """Return the ``metrics``, ``deltas`` and ``summary`` tables for one run.

    ``flow_meta`` holds the test flows, aligned row by row with ``y_true`` and
    ``y_pred``. Every group, ``default_group`` last, gets rows even when empty.
    """
    context = session_context(flow_meta, sessions, app_groups, default_group)
    groups = [*app_groups, default_group]
    deltas = within_app_delta(y_true, y_pred, context, groups)
    return {
        "metrics": corunner_metrics(y_true, y_pred, context, groups, zero_division),
        "deltas": deltas,
        "summary": summarize_deltas(deltas, groups),
    }


def composition_metrics(report: Mapping[str, pd.DataFrame]) -> dict[str, float]:
    """Flatten a :func:`composition_report` into MLflow metrics (NaN dropped).

    Names: ``comp_<group>_<with|without>_<accuracy|macro_f1|n_pcaps>`` and
    ``comp_<group>_<mean_delta|n_apps>``.
    """
    out: dict[str, float] = {}
    for row in report["metrics"].itertuples(index=False):
        prefix = f"comp_{row.corunner_group}_{row.condition}"
        out[f"{prefix}_accuracy"] = row.accuracy
        out[f"{prefix}_macro_f1"] = row.macro_f1
        out[f"{prefix}_n_pcaps"] = row.n_pcaps
    for row in report["summary"].itertuples(index=False):
        out[f"comp_{row.corunner_group}_mean_delta"] = row.mean_delta
        out[f"comp_{row.corunner_group}_n_apps"] = row.n_apps
    return {k: float(v) for k, v in out.items() if not pd.isna(v)}
