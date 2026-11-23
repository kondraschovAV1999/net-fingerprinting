import torch

from utils.Lightning.LightningModule import SequenceLightningModule


def _model():
    return torch.nn.Linear(8, 3)


def test_hparams_saved():
    lm = SequenceLightningModule(_model(), learning_rate=0.01, weight_decay=0.001)
    assert lm.hparams.learning_rate == 0.01
    assert lm.hparams.weight_decay == 0.001


def test_configure_optimizers():
    lm = SequenceLightningModule(_model())
    out = lm.configure_optimizers()
    assert "optimizer" in out
    assert out["lr_scheduler"]["scheduler"] is not None
    assert out["lr_scheduler"]["monitor"] == "val_loss"


def test_forward_shape():
    lm = SequenceLightningModule(_model())
    out = lm(torch.randn(4, 8))
    assert out.shape == (4, 3)
