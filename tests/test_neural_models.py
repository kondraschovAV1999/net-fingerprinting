import pytest
import torch

from models.Neural import NEURAL_MODELS, build_neural_model


def test_registry_has_four_models():
    assert set(NEURAL_MODELS) == {"cnn1d", "cnn_lstm", "gru", "lstm"}


@pytest.mark.parametrize("name", ["cnn1d", "cnn_lstm", "gru", "lstm"])
def test_forward_output_shape(name):
    model = build_neural_model(name, in_features=8, num_classes=3)
    x = torch.randn(4, 16, 8)  # (batch, seq_len, in_features)
    out = model(x)
    assert out.shape == (4, 3)


def test_params_passed_through():
    model = build_neural_model("gru", 8, 3, params={"hidden_size": 64})
    assert model.gru.hidden_size == 64


def test_unknown_model_raises():
    with pytest.raises(ValueError, match="Unknown model"):
        build_neural_model("transformer", 8, 3)
