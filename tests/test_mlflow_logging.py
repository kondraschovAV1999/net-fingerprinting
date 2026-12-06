from runner.runner import _config_sig, _flatten_config
from utils.schema.models import ModelSpec
from utils.schema.nn_train import NNTrainConfig
from utils.schema.train import TrainConfig
from visualization.confusion import confusion_matrix_figure


def test_experiment_name_default():
    assert TrainConfig().experiment_name == "net-fingerprinting"
    assert NNTrainConfig().experiment_name == "net-fingerprinting"


def test_flatten_config_dot_keys():
    cfg = TrainConfig(
        models=ModelSpec(name="foap", params={"n_min": 5, "tau_min": 20.0})
    )
    flat = _flatten_config(cfg)
    assert flat["data_splitting.strategy"] == "default"
    assert flat["models.name"] == "foap"
    assert flat["models.params.n_min"] == "5"
    assert flat["models.params.tau_min"] == "20.0"


def test_flatten_config_handles_none_and_list():
    cfg = TrainConfig(applications=["Gmail", "Copilot"], max_pcaps_per_app=None)
    flat = _flatten_config(cfg)
    assert flat["max_pcaps_per_app"] == ""
    assert flat["applications"] == "['Gmail', 'Copilot']"


def test_config_sig_deterministic_and_distinct():
    a = TrainConfig(models=ModelSpec(name="foap", params={"n_min": 5}))
    b = TrainConfig(models=ModelSpec(name="foap", params={"n_min": 6}))
    assert _config_sig(a) == _config_sig(a)
    assert _config_sig(a) != _config_sig(b)
    assert len(_config_sig(a)) == 8


def test_cm_figure_scales_with_class_count():
    small = confusion_matrix_figure([[1, 0], [0, 1]], ["a", "b"])
    large = confusion_matrix_figure(
        [[1] * 10 for _ in range(10)], [f"app_{i}" for i in range(10)]
    )
    assert large.get_size_inches()[0] > small.get_size_inches()[0]
