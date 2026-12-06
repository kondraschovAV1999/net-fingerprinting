import pandas as pd

from data.loaders import load_flow_data
from models.foap import FOAP
from runner.foap_runner import FOAPRunner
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
            # map by pcap_idx so each dataset holds BOTH apps (app_idx mapping would give single-class per dataset and crash FOAP's per-app OOB random forest)
            ds = datasets[pcap_idx % len(datasets)]
            for flow_idx in range(10):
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
    return TrainConfig(
        models=ModelSpec(name="foap"),
        data_splitting=DataSplittingConfig(n_folds=None, test_size=0.5),
        preprocessing=PreprocessingConfig(feature_config="foap"),
        combined_csv=str(tmp_path / "packets.csv"),
        base_output_folder=str(tmp_path / "out"),
        tracking_uri=f"sqlite:///{tmp_path}/mlflow.db",
    )


def test_foap_runner_holdout(tmp_path):
    pkt = _make_packet_df()
    pkt.to_csv(tmp_path / "packets.csv", index=False)
    cfg = _config(tmp_path)
    data = load_flow_data(cfg)
    runner = FOAPRunner(cfg, model_factory=lambda: FOAP(n_min=3, tau_min=0.0))
    result = runner.run(data)
    assert set(result.metrics.columns) >= {
        "model",
        "split",
        "accuracy",
        "macro_f1",
        "weighted_f1",
    }
    assert set(result.metrics["split"]) == {"train", "val", "test"}
    assert (tmp_path / "out" / "FOAP" / "foap" / "metadata.json").exists()


def test_foap_runner_lodo(tmp_path):
    pkt = _make_packet_df(datasets=("Qom", "Tehran_2"))
    pkt.to_csv(tmp_path / "packets.csv", index=False)
    cfg = _config(tmp_path)
    cfg.data_splitting.strategy = "leave_one_out"
    data = load_flow_data(cfg)
    runner = FOAPRunner(cfg, model_factory=lambda: FOAP(n_min=3, tau_min=0.0))
    result = runner.run(data)
    assert set(result.metrics["fold"].astype(str)) == {"Qom", "Tehran", "mean", "std"}


def test_foap_runner_test_index_aligns_with_predictions(tmp_path):
    pkt = _make_packet_df()
    pkt.to_csv(tmp_path / "packets.csv", index=False)
    cfg = _config(tmp_path)
    data = load_flow_data(cfg)
    runner = FOAPRunner(cfg, model_factory=lambda: FOAP(n_min=3, tau_min=0.0))
    result = runner.run(data)
    assert len(result.test_index) == len(result.y_true)
    assert list(data.y.iloc[result.test_index]) == list(result.y_true)
