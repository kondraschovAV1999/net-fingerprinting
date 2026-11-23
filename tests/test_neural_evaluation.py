import torch
from matplotlib.figure import Figure
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader

from evaluation.neural import (
    collect_predictions,
    confusion_matrix_figure,
    evaluate_splits,
)
from utils.Lightning.LightningDataModule import SequenceDataset


class _FixedModel(torch.nn.Module):
    """Always predicts class 1 (two classes)."""

    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        logits = torch.zeros(x.shape[0], 2)
        logits[:, 1] = 1.0
        return logits


def _make_dataloader(y):
    X = torch.randn(len(y), 4, 8)
    ds = SequenceDataset(X.numpy(), y.numpy())
    return DataLoader(ds, batch_size=4)


def _label_encoder():
    return LabelEncoder().fit(["Youtube", "Spotify"])


def test_collect_predictions_decodes_labels():
    y = torch.tensor([0, 0, 0, 1, 1, 1])
    dl = _make_dataloader(y)
    y_true, y_pred = collect_predictions(_FixedModel(), dl, _label_encoder())
    assert y_true == ["Spotify", "Spotify", "Spotify", "Youtube", "Youtube", "Youtube"]
    assert y_pred == ["Youtube"] * 6


class _FakeDataModule:
    def __init__(self, val_ds, test_ds, label_encoder):
        self._val = val_ds
        self._test = test_ds
        self.label_encoder = label_encoder

    def val_dataloader(self):
        return DataLoader(self._val, batch_size=4)

    def test_dataloader(self):
        return DataLoader(self._test, batch_size=4)


def test_evaluate_splits_returns_metric_rows():
    yv = torch.tensor([0, 0, 1, 1])
    yt = torch.tensor([0, 0, 1, 1])
    dm = _FakeDataModule(
        SequenceDataset(torch.randn(4, 4, 8).numpy(), yv.numpy()),
        SequenceDataset(torch.randn(4, 4, 8).numpy(), yt.numpy()),
        _label_encoder(),
    )
    rows, yt_true, yt_pred = evaluate_splits(
        "cnn1d", _FixedModel(), dm, zero_division=0
    )
    assert [r["split"] for r in rows] == ["val", "test"]
    for r in rows:
        assert r["model"] == "cnn1d"
        assert set(r) == {"model", "split", "accuracy", "macro_f1", "weighted_f1"}
    assert yt_true == ["Spotify", "Spotify", "Youtube", "Youtube"]
    assert yt_pred == ["Youtube"] * 4


def test_confusion_matrix_figure():
    fig = confusion_matrix_figure(
        ["Youtube", "Youtube", "Spotify"], ["Youtube", "Spotify", "Spotify"]
    )
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 2
