"""PyTorch Lightning data module for flow-sequence classification."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import pytorch_lightning as pl
import torch
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset

from data_splitting.split import split_by_pcap
from utils.schema.nn_train import NNTrainConfig

logger = logging.getLogger(__name__)


class SequenceDataset(Dataset):
    """Fixed-length sequence windows + integer labels.

    ``anchors`` (optional) holds each window's first-flow row position in the
    original ``FlowData``; it is metadata only and not served by the loader.
    """

    def __init__(
        self, X: np.ndarray, y: np.ndarray, anchors: np.ndarray | None = None
    ) -> None:
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.long)
        self.anchors = anchors

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


class SequenceDataModule(pl.LightningDataModule):
    """Builds sliding windows of per-flow features and serves DataLoaders."""

    def __init__(
        self,
        config: NNTrainConfig,
        flow_data,
        train_indices: np.ndarray | None = None,
        test_indices: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self._validate(config)
        self.config = config
        self.flow_data = flow_data
        self._outer_train = train_indices
        self._outer_test = test_indices
        self.in_features: int | None = None
        self.num_classes: int | None = None
        self.classes: list[str] = []
        self.label_encoder = LabelEncoder()
        self.file_sources: np.ndarray | None = None
        self.train_indices: np.ndarray | None = None
        self.val_indices: np.ndarray | None = None
        self.test_indices: np.ndarray | None = None
        self._flow_pos: np.ndarray | None = None
        self._train_ds: SequenceDataset | None = None
        self._val_ds: SequenceDataset | None = None
        self._test_ds: SequenceDataset | None = None
        self._prepared = False

    @staticmethod
    def _validate(config: NNTrainConfig) -> None:
        if config.seq_len < 1:
            raise ValueError("seq_len must be >= 1")
        if not (0 <= config.stride_pct <= 100):
            raise ValueError("stride_pct must be in [0, 100]")
        if config.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if not (0.0 < config.data_splitting.test_size < 1.0):
            raise ValueError("test_size must be in (0, 1)")
        if not (0.0 < config.val_size < 1.0):
            raise ValueError("val_size must be in (0, 1)")

    def setup(self, stage: str | None = None) -> None:
        if self._prepared:
            return
        cfg = self.config

        X = self.flow_data.X
        flow_meta = self.flow_data.flow_meta.copy()
        # Row position of each kept flow in the original FlowData.
        flow_pos = np.arange(len(flow_meta))

        # Drop pcaps with mixed applications (should not occur).
        mixed = (
            flow_meta.groupby("file_source")["application"]
            .nunique()
            .loc[lambda s: s > 1]
        )
        if not mixed.empty:
            for fsrc in mixed.index:
                logger.warning("pcap %s has mixed applications; skipping", fsrc)
            keep = ~flow_meta["file_source"].isin(mixed.index)
            flow_meta = flow_meta[keep]
            X = X.loc[keep]
            flow_pos = flow_pos[keep.to_numpy()]

        X_np = X.to_numpy(dtype=np.float32)
        fsrc = flow_meta["file_source"].to_numpy()
        app = flow_meta["application"].to_numpy()
        fstart = flow_meta["flow_start"].to_numpy()

        if self._outer_train is not None and self._outer_test is not None:
            train_idx = self._outer_train
            test_idx = self._outer_test
        else:
            train_idx, test_idx = split_by_pcap(flow_meta, cfg.data_splitting.test_size)
        sub = flow_meta.iloc[train_idx].reset_index(drop=True)
        tr_rel, val_rel = split_by_pcap(sub, cfg.val_size)
        val_idx = train_idx[val_rel]
        train_idx = train_idx[tr_rel]

        self.label_encoder.fit(app)
        self.classes = list(self.label_encoder.classes_)
        self.in_features = int(X_np.shape[1])
        self.num_classes = int(len(self.classes))
        self.file_sources = fsrc
        self.train_indices = train_idx
        self.val_indices = val_idx
        self.test_indices = test_idx
        self._flow_pos = flow_pos

        self._train_ds = self._build_dataset(X_np, fsrc, app, fstart, train_idx)
        self._val_ds = self._build_dataset(X_np, fsrc, app, fstart, val_idx)
        self._test_ds = self._build_dataset(X_np, fsrc, app, fstart, test_idx)

        for name, ds in (("val", self._val_ds), ("test", self._test_ds)):
            if len(ds) < self.config.batch_size:
                logger.warning(
                    "%s split has %d windows (fewer than batch_size %d); "
                    "early stopping may be noisy",
                    name,
                    len(ds),
                    self.config.batch_size,
                )
        self._prepared = True

    def _build_dataset(self, X_np, fsrc, app, fstart, indices) -> SequenceDataset:
        seq_len = self.config.seq_len
        stride = max(1, round(seq_len * self.config.stride_pct / 100))
        sub = pd.DataFrame(
            {
                "fsrc": fsrc[indices],
                "app": app[indices],
                "fstart": fstart[indices],
                "pos": indices,
            }
        )
        windows: list[np.ndarray] = []
        labels: list[str] = []
        anchors: list[int] = []
        for _, group in sub.groupby("fsrc", sort=False):
            order = group["fstart"].to_numpy().argsort(kind="stable")
            pos = group["pos"].to_numpy()[order]
            n = len(pos)
            if n < seq_len:
                logger.warning(
                    "pcap %s has %d flows (< seq_len %d); skipping",
                    group["fsrc"].iloc[0],
                    n,
                    seq_len,
                )
                continue
            for start in range(0, n - seq_len + 1, stride):
                windows.append(X_np[pos[start : start + seq_len]])
                labels.append(group["app"].iloc[0])
                anchors.append(int(self._flow_pos[pos[start]]))
        if not windows:
            raise ValueError(
                f"No windows produced for a split ({len(indices)} flows); "
                "lower seq_len or use more data"
            )
        Xw = np.stack(windows).astype(np.float32)
        y = self.label_encoder.transform(np.asarray(labels)).astype(np.int64)
        return SequenceDataset(Xw, y, np.asarray(anchors, dtype=np.int64))

    @property
    def test_window_index(self) -> np.ndarray:
        """FlowData row of each test window's first flow, in loader order."""
        if self._test_ds is None:
            raise RuntimeError("call setup() first")
        return self._test_ds.anchors

    def train_dataloader(self):
        return DataLoader(
            self._train_ds,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
        )

    def val_dataloader(self):
        return DataLoader(
            self._val_ds,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
        )

    def test_dataloader(self):
        return DataLoader(
            self._test_ds,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
        )
