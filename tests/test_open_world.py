import numpy as np
import pandas as pd

from data_splitting.filter import keep_unknown_in_mixed_sessions, relabel_unknown
from data_splitting.split import split_open_world
from evaluation.metrics import open_world_metrics


def _flow_meta():
    rows = []
    for app, n in [("Gmail", 4), ("Telegram", 4), ("unknown", 3)]:
        for i in range(n):
            rows.append(
                {
                    "file_source": f"{app}-{i}.pcap",
                    "application": app,
                    "capture_timestamp": 1000 + i,
                    "dataset_name": "Qom",
                }
            )
    return pd.DataFrame(rows)


def test_relabel_unknown():
    df = pd.DataFrame({"application": ["Gmail", "Youtube", "Spotify", "Telegram"]})
    out = relabel_unknown(df, ["Youtube", "Spotify"])
    assert list(out["application"]) == ["Gmail", "unknown", "unknown", "Telegram"]


def test_relabel_unknown_none_keeps_data():
    df = pd.DataFrame({"application": ["Gmail", "Youtube"]})
    assert relabel_unknown(df, None) is df
    assert relabel_unknown(df, []) is df


def test_split_open_world_routes_unknown_to_val_and_test():
    meta = _flow_meta()
    train, val, test = split_open_world(meta, test_size=0.5, val_size=0.15)
    assert "unknown" not in set(meta.iloc[train]["application"])
    assert "unknown" in set(meta.iloc[val]["application"])
    assert "unknown" in set(meta.iloc[test]["application"])
    assert set(meta.iloc[train]["application"]) == {"Gmail", "Telegram"}
    assert set(meta.iloc[val]["application"]) == {"Gmail", "Telegram", "unknown"}
    assert set(meta.iloc[test]["application"]) == {"Gmail", "Telegram", "unknown"}


def test_open_world_metrics():
    y_true = np.array(["Gmail", "Gmail", "Telegram", "unknown", "unknown"])
    y_pred = np.array(["Gmail", "Telegram", "Telegram", "unknown", "Gmail"])
    m = open_world_metrics(y_true, y_pred)
    assert abs(m["known_accuracy"] - 2 / 3) < 1e-9
    assert abs(m["known_f1_macro"] - 2 / 3) < 1e-9
    assert abs(m["unknown_rejection_rate"] - 0.5) < 1e-9
    assert abs(m["rejection_x_known_f1"] - 1 / 3) < 1e-9


def test_keep_unknown_in_mixed_sessions():
    df = pd.DataFrame(
        {
            "application": ["Gmail", "unknown", "unknown", "unknown"],
            "session": ["S1", "S1", "S2", "S3"],
        }
    )
    out = keep_unknown_in_mixed_sessions(df)
    # S1 holds a known app + unknown -> kept; S2/S3 are unknown-only -> dropped
    assert list(out["session"]) == ["S1", "S1"]
    assert list(out["application"]) == ["Gmail", "unknown"]


def test_keep_unknown_in_mixed_sessions_noop_without_session_column():
    df = pd.DataFrame({"application": ["Gmail", "unknown"]})
    assert len(keep_unknown_in_mixed_sessions(df)) == 2


def test_keep_unknown_in_mixed_sessions_noop_without_unknown():
    df = pd.DataFrame({"application": ["Gmail", "Telegram"], "session": ["S1", "S1"]})
    assert len(keep_unknown_in_mixed_sessions(df)) == 2
