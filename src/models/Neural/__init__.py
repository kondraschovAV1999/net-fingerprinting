"""Neural sequence model registry."""

from typing import Optional

from torch import nn

from models.Neural.CNN1D import CNN1D
from models.Neural.CNN_LSTM import CNNLSTMModel
from models.Neural.GRU import GRUModel
from models.Neural.LSTM import LSTMModel

NEURAL_MODELS = {
    "cnn1d": CNN1D,
    "cnn_lstm": CNNLSTMModel,
    "gru": GRUModel,
    "lstm": LSTMModel,
}


def build_neural_model(
    name: str,
    in_features: int,
    num_classes: int,
    params: Optional[dict] = None,
) -> nn.Module:
    """Instantiate a sequence model by name."""
    if name not in NEURAL_MODELS:
        raise ValueError(
            f"Unknown model {name!r}; expected one of {sorted(NEURAL_MODELS)}"
        )
    merged = dict(params or {})
    return NEURAL_MODELS[name](
        in_features=in_features, num_classes=num_classes, **merged
    )
