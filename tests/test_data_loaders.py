import pandas as pd

from data.loaders import load_flow_data
from utils.schema.models import ModelSpec
from utils.schema.preprocessing import PreprocessingConfig
from utils.schema.train import TrainConfig


def _make_packet_df():
    rows = []
    t0 = 1_700_000_000
    for app_idx, app in enumerate(["Youtube", "Spotify"]):
        for pcap_idx in range(2):
            ts = t0 + pcap_idx * 100
            for flow_idx in range(4):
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
                            "dataset_name": "Qom",
                        }
                    )
    return pd.DataFrame(rows)


def _config(tmp_path):
    return TrainConfig(
        combined_csv=str(tmp_path / "packets.csv"),
        models=ModelSpec(name="random_forest"),
        preprocessing=PreprocessingConfig(feature_config="basic"),
    )


def test_load_flow_data(tmp_path):
    pkt = _make_packet_df()
    pkt.to_csv(tmp_path / "packets.csv", index=False)
    data = load_flow_data(_config(tmp_path))
    assert data.X.shape[0] == 16  # 2 apps x 2 pcaps x 4 flows
    assert data.X.shape[1] == 8  # "basic" preset
    assert len(data.y) == 16
    assert set(data.y) == {"Youtube", "Spotify"}
    assert "file_source" in data.flow_meta.columns
    assert "flow_start" in data.flow_meta.columns
    assert data.flow_meta["file_source"].nunique() == 4
