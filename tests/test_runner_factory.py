import pytest

from runner.factory import build_model, make_runner, make_model_factory
from runner.ml_runner import MLRunner
from runner.nn_runner import NNRunner
from runner.foap_runner import FOAPRunner


def test_build_model_dispatch():
    class _D:
        X = None
        y = None

    # ml / foap build without data; nn needs in_features/num_classes
    from utils.schema.models import ModelSpec
    from utils.schema.train import TrainConfig

    ml_cfg = TrainConfig(models=ModelSpec(name="random_forest"))
    assert build_model("ml", ml_cfg, None) is not None

    foap_cfg = TrainConfig(models=ModelSpec(name="foap"))
    assert build_model("foap", foap_cfg, None) is not None


def test_make_runner_dispatch():
    from utils.schema.models import ModelSpec
    from utils.schema.nn_train import NNTrainConfig
    from utils.schema.train import TrainConfig

    ml_cfg = TrainConfig(models=ModelSpec(name="random_forest"))
    nn_cfg = NNTrainConfig(models=ModelSpec(name="cnn1d"))
    foap_cfg = TrainConfig(models=ModelSpec(name="foap"))

    assert isinstance(make_runner("ml", ml_cfg, lambda: None), MLRunner)
    assert isinstance(make_runner("nn", nn_cfg, lambda: None), NNRunner)
    assert isinstance(make_runner("foap", foap_cfg, lambda: None), FOAPRunner)


def test_unknown_training_raises():
    from utils.schema.models import ModelSpec
    from utils.schema.train import TrainConfig

    cfg = TrainConfig(models=ModelSpec(name="random_forest"))
    with pytest.raises(ValueError, match="Unknown training type"):
        make_runner("nope", cfg, lambda: None)
