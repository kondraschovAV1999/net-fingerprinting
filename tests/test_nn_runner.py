import pandas as pd
import torch

from data.loaders import load_flow_data
from models.Neural import build_neural_model
from runner.nn_runner import NNRunner
from utils.schema.composition import CompositionConfig, SessionSpec
from utils.schema.data_splitting import DataSplittingConfig
from utils.schema.models import ModelSpec
from utils.schema.nn_train import NNTrainConfig
from utils.schema.preprocessing import PreprocessingConfig


def _make_packet_df(datasets=("Qom",)):
    rows = []
    t0 = 1_700_000_000
    for app_idx, app in enumerate(["Youtube", "Spotify"]):
        for pcap_idx in range(4):
            ts = t0 + pcap_idx * 100
            ds = datasets[pcap_idx % len(datasets)]
            for flow_idx in range(16):
                for pkt in range(3):
                    rows.append(
                        {
                            "src_ip": "10.0.0.1",
                            "dst_ip": f"8.{app_idx}.{pcap_idx}.{flow_idx}",
                            "src_port": 40000 + flow_idx,
                            "dst_port": 443,
                            "protocol": "TCP",
                            "time": float(ts + flow_idx * 10 + pkt),
                            "len": 100 + pkt,
                            "file_source": f"{app}_{pcap_idx}.pcap",
                            "application": app,
                            "capture_timestamp": float(ts),
                            "dataset_name": ds,
                        }
                    )
    return pd.DataFrame(rows)


def _config(tmp_path):
    return NNTrainConfig(
        models=ModelSpec(name="cnn1d"),
        data_splitting=DataSplittingConfig(test_size=0.3, seed=42),
        preprocessing=PreprocessingConfig(feature_config="basic"),
        combined_csv=str(tmp_path / "packets.csv"),
        base_output_folder=str(tmp_path / "out"),
        tracking_uri=f"sqlite:///{tmp_path}/mlflow.db",
        seq_len=8,
        stride_pct=50,
        val_size=0.5,
        batch_size=4,
        epochs=1,
        num_workers=0,
        accelerator="cpu",
    )


def test_nn_runner(tmp_path):
    pkt = _make_packet_df()
    pkt.to_csv(tmp_path / "packets.csv", index=False)
    cfg = _config(tmp_path)
    data = load_flow_data(cfg)
    runner = NNRunner(
        cfg,
        model_factory=lambda: build_neural_model(
            "cnn1d", data.X.shape[1], data.y.nunique()
        ),
    )
    result = runner.run(data)
    assert set(result.metrics.columns) >= {
        "model",
        "split",
        "accuracy",
        "macro_f1",
        "weighted_f1",
    }
    assert set(result.metrics["split"]) == {"val", "test"}
    assert (tmp_path / "out" / "NN" / "cnn1d" / "metadata.json").exists()


def test_nn_runner_lodo(tmp_path):
    pkt = _make_packet_df(datasets=("Qom", "Tehran_2"))
    pkt.to_csv(tmp_path / "packets.csv", index=False)
    cfg = _config(tmp_path)
    cfg.data_splitting.strategy = "leave_one_out"
    data = load_flow_data(cfg)
    runner = NNRunner(
        cfg,
        model_factory=lambda: build_neural_model(
            "cnn1d", data.X.shape[1], data.y.nunique()
        ),
    )
    result = runner.run(data)
    assert set(result.metrics["fold"].astype(str)) == {"Qom", "Tehran", "mean", "std"}


def _nn_runner(cfg, data):
    return NNRunner(
        cfg,
        model_factory=lambda: build_neural_model(
            "cnn1d", data.X.shape[1], data.y.nunique()
        ),
    )


def test_nn_runner_test_index_aligns_with_predictions(tmp_path):
    pkt = _make_packet_df()
    pkt.to_csv(tmp_path / "packets.csv", index=False)
    cfg = _config(tmp_path)
    data = load_flow_data(cfg)
    result = _nn_runner(cfg, data).run(data)
    assert len(result.test_index) == len(result.y_true)
    assert list(data.y.iloc[result.test_index]) == list(result.y_true)


def test_nn_runner_lodo_test_index_pools_folds(tmp_path):
    pkt = _make_packet_df(datasets=("Qom", "Tehran_2"))
    pkt.to_csv(tmp_path / "packets.csv", index=False)
    cfg = _config(tmp_path)
    cfg.data_splitting.strategy = "leave_one_out"
    data = load_flow_data(cfg)
    result = _nn_runner(cfg, data).run(data)
    assert len(result.test_index) == len(result.y_true)
    assert list(data.y.iloc[result.test_index]) == list(result.y_true)
    tested = set(data.flow_meta["dataset_name"].iloc[result.test_index])
    assert tested == {"Qom", "Tehran_2"}


def test_nn_runner_logs_composition(tmp_path):
    pkt = _make_packet_df()
    pkt.to_csv(tmp_path / "packets.csv", index=False)
    cfg = _config(tmp_path)
    t0 = 1_700_000_000
    cfg.composition = CompositionConfig(
        enabled=True,
        app_groups={"streaming": ["Youtube", "Spotify"]},
        sessions={
            f"S-{i}": SessionSpec("Qom", t0 + i * 100, ["Youtube", "Spotify", "Gmail"])
            for i in range(4)
        },
    )
    data = load_flow_data(cfg)
    _nn_runner(cfg, data).run(data)
    out = tmp_path / "out" / "NN" / "cnn1d"
    summary = pd.read_csv(out / "composition_summary.csv")
    assert list(summary["corunner_group"]) == ["streaming", "other"]
