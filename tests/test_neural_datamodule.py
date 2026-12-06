import numpy as np
import pandas as pd
import pytest
import torch

from data.flow_data import FlowData
from data.loaders import load_flow_data
from utils.Lightning.LightningDataModule import SequenceDataModule
from utils.schema.data_splitting import DataSplittingConfig
from utils.schema.models import ModelSpec
from utils.schema.nn_train import NNTrainConfig
from utils.schema.preprocessing import PreprocessingConfig


def _make_packet_df():
    rows = []
    t0 = 1_700_000_000
    for app_idx, app in enumerate(["Youtube", "Spotify", "Gmail"]):
        for pcap_idx in range(3):
            fsrc = f"{app}_{pcap_idx}.pcap"
            ts = t0 + pcap_idx * 100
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
                            "file_source": fsrc,
                            "application": app,
                            "capture_timestamp": float(ts),
                            "dataset_name": "Qom",
                        }
                    )
    return pd.DataFrame(rows)


def _make_two_dataset_packet_df():
    rows = []
    t0 = 1_700_000_000
    for app_idx, app in enumerate(["Youtube", "Spotify"]):
        for pcap_idx in range(3):
            ds = "Qom" if app_idx == 0 else "Tehran_2"
            fsrc = f"{app}_{pcap_idx}.pcap"
            ts = t0 + pcap_idx * 100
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
                            "file_source": fsrc,
                            "application": app,
                            "capture_timestamp": float(ts),
                            "dataset_name": ds,
                        }
                    )
    return pd.DataFrame(rows)


def _config(tmp_path):
    return NNTrainConfig(
        combined_csv=str(tmp_path / "packets.csv"),
        models=ModelSpec(name="cnn1d"),
        data_splitting=DataSplittingConfig(test_size=0.3, seed=42),
        preprocessing=PreprocessingConfig(feature_config="basic"),
        seq_len=8,
        stride_pct=50,
        val_size=0.5,
        batch_size=4,
        num_workers=0,
    )


def _write_and_setup(tmp_path):
    pkt = _make_packet_df()
    pkt.to_csv(tmp_path / "packets.csv", index=False)
    cfg = _config(tmp_path)
    flow_data = load_flow_data(cfg)
    dm = SequenceDataModule(cfg, flow_data)
    dm.setup("fit")
    return dm


def test_setup_exposes_shapes(tmp_path):
    dm = _write_and_setup(tmp_path)
    assert dm.in_features == 8  # "basic" preset has 8 general features
    assert dm.num_classes == 3
    assert len(dm.classes) == 3


def test_splits_are_pcap_disjoint(tmp_path):
    dm = _write_and_setup(tmp_path)
    fs = dm.file_sources
    tr = set(fs[dm.train_indices])
    va = set(fs[dm.val_indices])
    te = set(fs[dm.test_indices])
    assert tr & va == set()
    assert tr & te == set()
    assert va & te == set()
    assert len(tr) == len(va) == len(te) == 3


def test_window_counts(tmp_path):
    dm = _write_and_setup(tmp_path)
    # 16 flows, seq_len 8, stride 4 -> (16-8)//4+1 = 3 windows per pcap; 3 pcaps each split
    assert len(dm._train_ds) == 9
    assert len(dm._val_ds) == 9
    assert len(dm._test_ds) == 9


def test_dataloader_batch_shape(tmp_path):
    dm = _write_and_setup(tmp_path)
    x, y = next(iter(dm.train_dataloader()))
    assert x.shape == (4, 8, 8)  # batch, seq_len, in_features
    assert y.shape == (4,)
    assert y.dtype == torch.long


def test_stride_pct_zero_clamps_to_one(tmp_path):
    cfg = _config(tmp_path)
    cfg.stride_pct = 0
    pkt = _make_packet_df()
    pkt.to_csv(tmp_path / "packets.csv", index=False)
    dm = SequenceDataModule(cfg, load_flow_data(cfg))
    dm.setup("fit")
    # stride 1 -> (16-8)//1+1 = 9 windows per pcap
    assert len(dm._train_ds) == 3 * 9


def test_invalid_stride_pct_raises(tmp_path):
    cfg = _config(tmp_path)
    cfg.stride_pct = 101
    with pytest.raises(ValueError, match="stride_pct"):
        SequenceDataModule(cfg, None)


def test_datamodule_accepts_injected_indices(tmp_path):
    pkt = _make_two_dataset_packet_df()
    pkt.to_csv(tmp_path / "packets.csv", index=False)
    cfg = _config(tmp_path)
    flow_data = load_flow_data(cfg)
    meta = flow_data.flow_meta
    train_idx = np.flatnonzero(meta["dataset_name"].to_numpy() == "Qom")
    test_idx = np.flatnonzero(meta["dataset_name"].to_numpy() == "Tehran_2")

    dm = SequenceDataModule(
        cfg, flow_data, train_indices=train_idx, test_indices=test_idx
    )
    dm.setup("fit")

    assert dm.train_indices is not None
    assert dm.test_indices is not None
    assert set(dm.test_indices).issubset(set(test_idx))
    assert set(dm.train_indices).issubset(set(train_idx))


def test_thin_split_warns(tmp_path, caplog):
    cfg = _config(tmp_path)
    cfg.batch_size = 100
    pkt = _make_packet_df()
    pkt.to_csv(tmp_path / "packets.csv", index=False)
    dm = SequenceDataModule(cfg, load_flow_data(cfg))
    dm.setup("fit")
    assert any("fewer than batch_size" in r.message for r in caplog.records)


def test_test_window_index_points_at_each_windows_first_flow(tmp_path):
    dm = _write_and_setup(tmp_path)
    idx = dm.test_window_index
    meta = dm.flow_data.flow_meta
    assert len(idx) == len(dm._test_ds)
    # Each window's label is its anchor flow's application.
    labels = dm.label_encoder.inverse_transform(dm._test_ds.y.numpy())
    assert list(meta["application"].iloc[idx]) == list(labels)
    # 16 flows per pcap, seq_len 8, stride 4 -> windows start at flows 0, 4, 8
    # (ordered by flow_start within the pcap).
    for fsrc, anchors in pd.Series(idx).groupby(meta["file_source"].iloc[idx].values):
        pcap_pos = np.flatnonzero(meta["file_source"].to_numpy() == fsrc)
        ordered = pcap_pos[meta["flow_start"].to_numpy()[pcap_pos].argsort(kind="stable")]
        assert list(anchors) == list(ordered[[0, 4, 8]])


def test_test_window_index_maps_past_dropped_mixed_pcaps(tmp_path):
    pkt = _make_packet_df()
    pkt.to_csv(tmp_path / "packets.csv", index=False)
    cfg = _config(tmp_path)
    data = load_flow_data(cfg)
    # Make one pcap mixed so setup() drops it and positions shift.
    meta = data.flow_meta.copy()
    first_pcap = meta["file_source"].iloc[0]
    meta.iloc[0, meta.columns.get_loc("application")] = "Spotify"
    data = FlowData(X=data.X, y=meta["application"], flow_meta=meta)

    dm = SequenceDataModule(cfg, data)
    dm.setup("fit")

    test_pcaps = set(dm.file_sources[dm.test_indices])
    anchor_pcaps = set(meta["file_source"].iloc[dm.test_window_index])
    assert first_pcap not in anchor_pcaps
    assert anchor_pcaps == test_pcaps
