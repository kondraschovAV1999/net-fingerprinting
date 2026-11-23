import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from runner.runner import LoadedData, Runner
from utils.schema.data_splitting import DataSplittingConfig
from utils.schema.models import ModelSpec
from utils.schema.train import TrainConfig


def _make_packet_df():
    rows = []
    t0 = 1_700_000_000
    for app_idx, app in enumerate(["Youtube", "Spotify"]):
        for pcap_idx in range(2):
            fsrc = f"{app}_{pcap_idx}.pcap"
            ts = t0 + pcap_idx * 100
            for flow_idx in range(3):
                for pkt in range(5):
                    rows.append(
                        {
                            "src_ip": "10.0.0.1",
                            "dst_ip": f"8.{app_idx}.{pcap_idx}.{flow_idx}",
                            "src_port": 40000 + flow_idx,
                            "dst_port": 443,
                            "protocol": "TCP",
                            "time": float(ts + pkt),
                            "len": 100 + pkt,
                            "file_source": fsrc,
                            "application": app,
                            "capture_timestamp": float(ts),
                            "dataset_name": "Qom",
                        }
                    )
    return pd.DataFrame(rows)


def _config(tmp_path, n_folds=None, test_size=0.5):
    return TrainConfig(
        dataset="Qom",
        models=ModelSpec(name="decision_tree", params={}),
        data_splitting=DataSplittingConfig(n_folds=n_folds, test_size=test_size),
        combined_csv=str(tmp_path / "packets.csv"),
        base_output_folder=str(tmp_path / "out"),
        tracking_uri=f"sqlite:///{tmp_path}/mlflow.db",
    )


def test_load_data(tmp_path):
    pkt = _make_packet_df()
    pkt.to_csv(tmp_path / "packets.csv", index=False)
    runner = Runner(_config(tmp_path))
    data = runner.load_data()
    assert isinstance(data, LoadedData)
    assert data.X.shape[0] == 12  # 2 apps x 2 pcaps x 3 flows
    assert len(data.y) == 12
    assert set(data.y) == {"Youtube", "Spotify"}


def test_train_model_fits(tmp_path):
    runner = Runner(_config(tmp_path))
    X = pd.DataFrame(np.random.RandomState(0).rand(20, 4))
    y = np.array([0, 1] * 10)
    model = runner.train_model("decision_tree", {}, X, y)
    assert hasattr(model, "predict")


def test_evaluate_model_returns_metrics(tmp_path):
    runner = Runner(_config(tmp_path))
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.rand(40, 4))
    y = np.array([0, 1] * 20)
    le = LabelEncoder().fit(y)
    model = runner.train_model("decision_tree", {}, X, y)
    metrics = runner.evaluate_model(model, X, pd.Series(y), le, np.arange(40))
    assert set(metrics) == {"accuracy", "macro_f1", "weighted_f1"}


def test_run_holdout_end_to_end(tmp_path):
    pkt = _make_packet_df()
    pkt.to_csv(tmp_path / "packets.csv", index=False)
    runner = Runner(_config(tmp_path))
    out = runner.run(resolved_cfg={"dataset": "Qom"})

    model_dir = tmp_path / "out" / "ML" / "decision_tree"
    assert (model_dir / "metrics.csv").exists()
    assert (model_dir / "classification_report.csv").exists()
    assert (model_dir / "confusion_matrix.csv").exists()
    assert (model_dir / "metadata.json").exists()
    assert (tmp_path / "mlflow.db").exists()
    assert not out.empty
    assert {"accuracy", "macro_f1", "weighted_f1"} <= set(out.columns)


def test_run_cv_end_to_end(tmp_path):
    pkt = _make_packet_df()
    pkt.to_csv(tmp_path / "packets.csv", index=False)
    runner = Runner(_config(tmp_path, n_folds=2))
    out = runner.run(resolved_cfg={"dataset": "Qom"})

    model_dir = tmp_path / "out" / "ML" / "decision_tree"
    assert (model_dir / "metrics.csv").exists()
    assert (model_dir / "metadata.json").exists()
    assert set(out["fold"].astype(str)) == {"0", "1", "mean", "std"}
