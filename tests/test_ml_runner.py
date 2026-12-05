import numpy as np
import pandas as pd

from data.flow_data import FlowData
from data.loaders import load_flow_data
from models.classical.classifiers import build_classifier
from runner.ml_runner import MLRunner
from utils.schema.data_splitting import DataSplittingConfig
from utils.schema.models import ModelSpec
from utils.schema.preprocessing import PreprocessingConfig
from utils.schema.train import TrainConfig


def _make_packet_df(datasets=("Qom",)):
    rows = []
    t0 = 1_700_000_000
    for app_idx, app in enumerate(["Youtube", "Spotify"]):
        for pcap_idx in range(5):
            ts = t0 + pcap_idx * 100
            ds = datasets[app_idx % len(datasets)]
            for flow_idx in range(6):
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


def _config(tmp_path, n_folds=None):
    strategy = "cross_validation" if n_folds is not None else "default"
    return TrainConfig(
        models=ModelSpec(name="decision_tree"),
        data_splitting=DataSplittingConfig(
            strategy=strategy, n_folds=n_folds, test_size=0.5
        ),
        preprocessing=PreprocessingConfig(feature_config="basic"),
        combined_csv=str(tmp_path / "packets.csv"),
        base_output_folder=str(tmp_path / "out"),
        tracking_uri=f"sqlite:///{tmp_path}/mlflow.db",
    )


def _runner(tmp_path, n_folds=None):
    pkt = _make_packet_df()
    pkt.to_csv(tmp_path / "packets.csv", index=False)
    cfg = _config(tmp_path, n_folds)
    data = load_flow_data(cfg)
    return MLRunner(
        cfg, model_factory=lambda: build_classifier("decision_tree", {})
    ), data


def test_ml_runner_holdout(tmp_path):
    runner, data = _runner(tmp_path)
    result = runner.run(data)
    assert set(result.metrics.columns) >= {
        "model",
        "split",
        "accuracy",
        "macro_f1",
        "weighted_f1",
    }
    assert set(result.metrics["split"]) == {"train", "val", "test"}
    assert (tmp_path / "out" / "ML" / "decision_tree" / "metadata.json").exists()


def test_ml_runner_cv(tmp_path):
    runner, data = _runner(tmp_path, n_folds=2)
    result = runner.run(data)
    assert set(result.metrics["fold"].astype(str)) == {"0", "1", "mean", "std"}


def test_ml_runner_lodo(tmp_path):
    pkt = _make_packet_df(datasets=("Qom", "Tehran_2"))
    pkt.to_csv(tmp_path / "packets.csv", index=False)
    cfg = _config(tmp_path)
    cfg.data_splitting.strategy = "leave_one_out"
    data = load_flow_data(cfg)
    runner = MLRunner(cfg, model_factory=lambda: build_classifier("decision_tree", {}))
    result = runner.run(data)
    assert set(result.metrics["fold"].astype(str)) == {"Qom", "Tehran", "mean", "std"}
