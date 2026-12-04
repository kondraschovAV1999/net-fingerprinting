from utils.schema.nn_train import NNTrainConfig
from utils.schema.train import TrainConfig


def test_experiment_name_default():
    assert TrainConfig().experiment_name == "net-fingerprinting"
    assert NNTrainConfig().experiment_name == "net-fingerprinting"
