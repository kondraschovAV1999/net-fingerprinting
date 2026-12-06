from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from hydra import compose, initialize

from evaluation.composition import (
    build_group_lookup,
    composition_metrics,
    composition_report,
    corunner_metrics,
    session_context,
    summarize_deltas,
    within_app_delta,
)
from utils.schema.composition import SessionSpec
from utils.schema.nn_train import NNTrainConfig
from utils.schema.train import TrainConfig

GROUPS = {
    "browser": ["Google Chrome"],
    "communication": ["Gmail", "Telegram"],
    "streaming": ["Youtube"],
}

SESSIONS = {
    "S-1": {"dataset": "Qom", "capture_timestamp": 100, "apps": ["Gmail", "Youtube", "Google Chrome"]},
    "S-2": {"dataset": "Qom", "capture_timestamp": 200, "apps": ["Gmail", "Duolingo", "Canva"]},
    "S-3": {"dataset": "Qom", "capture_timestamp": 300, "apps": ["Youtube", "Telegram", "Canva"]},
}


def _flow_meta(flows_per_pcap: dict[tuple[int, str], int]) -> pd.DataFrame:
    rows = []
    for (ts, app), n in flows_per_pcap.items():
        for _ in range(n):
            rows.append(
                {
                    "file_source": f"{ts}_{app}_1-1.pcap",
                    "application": app,
                    "dataset_name": "Qom",
                    "capture_timestamp": ts,
                }
            )
    df = pd.DataFrame(rows)
    df.index = [f"flow{i}" for i in range(len(df))]
    return df


def test_build_group_lookup_case_insensitive():
    lookup = build_group_lookup({"comm": [" GMAIL ", "Telegram"]})
    assert lookup == {"gmail": "comm", "telegram": "comm"}


def test_build_group_lookup_rejects_app_in_two_groups():
    with pytest.raises(ValueError, match="both"):
        build_group_lookup({"a": ["Gmail"], "b": ["gmail"]})


def test_build_group_lookup_rejects_group_named_default():
    with pytest.raises(ValueError, match="default_group"):
        build_group_lookup({"other": ["Gmail"]}, default_group="other")


def test_session_context_columns_and_index():
    fm = _flow_meta({(100, "Gmail"): 2, (200, "Gmail"): 1, (300, "Youtube"): 1})
    ctx = session_context(fm, SESSIONS, GROUPS)

    assert list(ctx.index) == list(fm.index)
    gmail_s1 = ctx.loc["flow0"]
    assert gmail_s1["session"] == "S-1"
    assert gmail_s1["app_group"] == "communication"
    assert gmail_s1["co_apps"] == ("Google Chrome", "Youtube")
    assert gmail_s1["co_groups"] == ("browser", "streaming")
    assert gmail_s1["composition"] == "browser+communication+streaming"

    gmail_s2 = ctx.loc["flow2"]
    assert gmail_s2["co_groups"] == ("other",)  # Duolingo, Canva are ungrouped
    assert gmail_s2["composition"] == "communication+other"

    youtube_s3 = ctx.loc["flow3"]
    assert youtube_s3["co_apps"] == ("Canva", "Telegram")
    assert youtube_s3["co_groups"] == ("communication", "other")


def test_session_context_accepts_session_spec_dataclasses():
    specs = {
        name: SessionSpec(s["dataset"], s["capture_timestamp"], s["apps"])
        for name, s in SESSIONS.items()
    }
    fm = _flow_meta({(100, "Gmail"): 1})
    ctx = session_context(fm, specs, GROUPS)
    assert ctx.iloc[0]["session"] == "S-1"


def test_session_context_matches_app_case_insensitively():
    fm = _flow_meta({(100, "gmail"): 1})
    ctx = session_context(fm, SESSIONS, GROUPS)
    assert ctx.iloc[0]["co_apps"] == ("Google Chrome", "Youtube")


def test_session_context_raises_for_unknown_session():
    fm = _flow_meta({(999, "Gmail"): 1})
    with pytest.raises(ValueError, match="No session roster entry"):
        session_context(fm, SESSIONS, GROUPS)


def test_session_context_matches_on_dataset_too():
    fm = _flow_meta({(100, "Gmail"): 1})
    fm["dataset_name"] = "Iraq"
    with pytest.raises(ValueError, match="No session roster entry"):
        session_context(fm, SESSIONS, GROUPS)


def test_session_context_raises_if_app_not_in_session():
    fm = _flow_meta({(100, "Telegram"): 1})
    with pytest.raises(ValueError, match="not in session"):
        session_context(fm, SESSIONS, GROUPS)


def test_corunner_metrics_with_and_without():
    # Gmail@S-1 (co: browser, streaming): 2 flows, 1 correct.
    # Gmail@S-2 (co: other): 1 flow, correct.
    # Youtube@S-3 (co: communication, other): 1 flow, wrong.
    fm = _flow_meta({(100, "Gmail"): 2, (200, "Gmail"): 1, (300, "Youtube"): 1})
    ctx = session_context(fm, SESSIONS, GROUPS)
    y_true = ["Gmail", "Gmail", "Gmail", "Youtube"]
    y_pred = ["Gmail", "Youtube", "Gmail", "Gmail"]

    out = corunner_metrics(y_true, y_pred, ctx).set_index(["corunner_group", "condition"])

    assert list(out.index.get_level_values(0).unique()) == [
        "browser",
        "communication",
        "other",
        "streaming",
    ]
    with_streaming = out.loc[("streaming", "with")]
    assert with_streaming["n_flows"] == 2
    assert with_streaming["n_pcaps"] == 1
    assert with_streaming["accuracy"] == 0.5
    # Only Gmail is present in this subset, so macro-F1 is Gmail's F1 alone.
    assert with_streaming["macro_f1"] == pytest.approx(2 / 3)

    without_streaming = out.loc[("streaming", "without")]
    assert without_streaming["n_flows"] == 2
    assert without_streaming["n_sessions"] == 2
    assert without_streaming["n_apps"] == 2
    assert without_streaming["accuracy"] == 0.5


def test_corunner_metrics_empty_condition_is_nan():
    fm = _flow_meta({(100, "Gmail"): 1})
    ctx = session_context(fm, SESSIONS, GROUPS)
    out = corunner_metrics(["Gmail"], ["Gmail"], ctx, groups=["browser"])
    without = out.set_index("condition").loc["without"]
    assert without["n_flows"] == 0
    assert np.isnan(without["accuracy"]) and np.isnan(without["macro_f1"])


def test_corunner_metrics_rejects_misaligned_inputs():
    fm = _flow_meta({(100, "Gmail"): 2})
    ctx = session_context(fm, SESSIONS, GROUPS)
    with pytest.raises(ValueError, match="length mismatch"):
        corunner_metrics(["Gmail"], ["Gmail"], ctx)


def test_within_app_delta_weights_pcaps_equally():
    # Gmail@S-1 (with streaming): 1 flow, correct -> pcap accuracy 1.0
    # Gmail@S-2 (without streaming): 4 flows, 1 correct -> pcap accuracy 0.25
    fm = _flow_meta({(100, "Gmail"): 1, (200, "Gmail"): 4})
    ctx = session_context(fm, SESSIONS, GROUPS)
    y_true = ["Gmail"] * 5
    y_pred = ["Gmail", "Gmail", "Youtube", "Youtube", "Youtube"]

    out = within_app_delta(y_true, y_pred, ctx, groups=["streaming"])

    assert len(out) == 1
    row = out.iloc[0]
    assert row["application"] == "Gmail"
    assert (row["n_pcaps_with"], row["n_pcaps_without"]) == (1, 1)
    assert row["acc_with"] == 1.0
    assert row["acc_without"] == 0.25
    assert row["delta"] == 0.75


def test_within_app_delta_skips_apps_seen_one_way_only():
    # Youtube appears only in S-3 (no browser co-runner): no browser comparison.
    fm = _flow_meta({(100, "Gmail"): 1, (200, "Gmail"): 1, (300, "Youtube"): 1})
    ctx = session_context(fm, SESSIONS, GROUPS)
    out = within_app_delta(["Gmail", "Gmail", "Youtube"], ["Gmail"] * 3, ctx)
    browser = out[out["corunner_group"] == "browser"]
    assert list(browser["application"]) == ["Gmail"]
    assert "Youtube" not in set(out["application"])


def test_summarize_deltas_keeps_requested_empty_groups():
    deltas = pd.DataFrame(
        {
            "corunner_group": ["streaming", "streaming"],
            "application": ["Gmail", "Telegram"],
            "delta": [0.2, -0.4],
        }
    )
    out = summarize_deltas(deltas, groups=["browser", "streaming"]).set_index(
        "corunner_group"
    )
    assert out.loc["browser", "n_apps"] == 0
    assert np.isnan(out.loc["browser", "mean_delta"])
    assert out.loc["streaming", "n_apps"] == 2
    assert out.loc["streaming", "mean_delta"] == pytest.approx(-0.1)
    assert out.loc["streaming", "min_delta"] == -0.4
    assert out.loc["streaming", "max_delta"] == 0.2


def test_composition_report_tables_and_group_order():
    fm = _flow_meta({(100, "Gmail"): 1, (200, "Gmail"): 1})
    report = composition_report(fm, ["Gmail"] * 2, ["Gmail", "Youtube"], SESSIONS, GROUPS)

    assert set(report) == {"metrics", "deltas", "summary"}
    expected = ["browser", "communication", "streaming", "other"]  # default last
    assert list(report["summary"]["corunner_group"]) == expected
    assert list(report["metrics"]["corunner_group"].unique()) == expected


def test_composition_metrics_names_and_drops_nan():
    # Gmail@S-1 (co: browser, streaming) correct; Gmail@S-2 (co: other) wrong.
    fm = _flow_meta({(100, "Gmail"): 1, (200, "Gmail"): 1})
    report = composition_report(fm, ["Gmail"] * 2, ["Gmail", "Youtube"], SESSIONS, GROUPS)
    metrics = composition_metrics(report)

    assert metrics["comp_streaming_with_accuracy"] == 1.0
    assert metrics["comp_streaming_without_accuracy"] == 0.0
    assert metrics["comp_streaming_with_n_pcaps"] == 1.0
    assert metrics["comp_streaming_mean_delta"] == 1.0
    assert metrics["comp_streaming_n_apps"] == 1.0
    # No test flow has a communication co-runner: NaN accuracy and delta dropped.
    assert "comp_communication_with_accuracy" not in metrics
    assert "comp_communication_mean_delta" not in metrics
    assert metrics["comp_communication_with_n_pcaps"] == 0.0
    assert metrics["comp_communication_n_apps"] == 0.0


# --- the shipped config -------------------------------------------------------

CONFIG = Path(__file__).resolve().parents[1] / "config" / "composition" / "default.yaml"
DEFAULT_APPS = ["Gmail", "Google Drive", "Telegram", "Copilot", "Youtube", "Spotify"]


@pytest.fixture(scope="module")
def composition_cfg():
    return OmegaConf.to_container(OmegaConf.load(CONFIG))


def test_config_roster_is_complete_qom(composition_cfg):
    sessions = composition_cfg["sessions"]
    assert len(sessions) == 53
    assert {s["dataset"] for s in sessions.values()} == {"Qom"}
    assert all(len(s["apps"]) == 3 for s in sessions.values())
    assert len({s["capture_timestamp"] for s in sessions.values()}) == 53
    apps = {a for s in sessions.values() for a in s["apps"]}
    assert len(apps) == 36


def test_config_groups_name_real_apps(composition_cfg):
    lookup = build_group_lookup(
        composition_cfg["app_groups"], composition_cfg["default_group"]
    )
    roster_apps = {
        a.lower() for s in composition_cfg["sessions"].values() for a in s["apps"]
    }
    assert set(lookup) <= roster_apps  # catches typos such as "YouTube"
    assert {a.lower() for a in DEFAULT_APPS} <= set(lookup)


def _train_config(overrides, schema):
    """Compose like train.py: merge the composed config into the schema."""
    with initialize(version_base=None, config_path="../config"):
        cfg = compose(config_name="default", overrides=overrides)
    user_cfg = OmegaConf.create(
        {k: v for k, v in cfg.items() if k not in ("hydra", "training")}
    )
    return OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(schema), user_cfg))


def test_composition_off_by_default():
    cfg = _train_config(["training=ml", "models=ml/random_forest"], TrainConfig)
    assert cfg.composition.enabled is False
    assert cfg.composition.sessions == {}


@pytest.mark.parametrize(
    "overrides, schema",
    [
        (["training=ml", "models=ml/random_forest"], TrainConfig),
        (["training=foap", "models=foap/default"], TrainConfig),
        (["training=nn", "models=nn/cnn1d"], NNTrainConfig),
    ],
)
def test_composition_default_merges_into_schema(overrides, schema):
    cfg = _train_config([*overrides, "composition=default"], schema)
    comp = cfg.composition
    assert comp.enabled is True
    assert len(comp.sessions) == 53
    assert comp.sessions["Qom-01"] == SessionSpec(
        "Qom", 1711364914, ["Copilot", "Google Chrome", "Google Drive"]
    )
    assert comp.default_group == "other"
