from hydra import compose, initialize


def test_default_composes_ml():
    with initialize(version_base=None, config_path="../config"):
        cfg = compose(config_name="default")
    assert cfg.training == "ml"
    assert cfg.models.name == "random_forest"
    assert cfg.dataset == "Qom"
    assert cfg.tracking_uri == "sqlite:///mlflow.db"
    assert cfg.autolog == "sklearn"


def test_default_nn_override():
    with initialize(version_base=None, config_path="../config"):
        cfg = compose(config_name="default", overrides=["training=nn", "models=nn/gru"])
    assert cfg.training == "nn"
    assert cfg.models.name == "gru"
    assert cfg.autolog == "pytorch"
    assert cfg.accelerator == "gpu"
    assert cfg.seq_len == 64


def test_default_foap_override():
    with initialize(version_base=None, config_path="../config"):
        cfg = compose(
            config_name="default", overrides=["training=foap", "models=foap/default"]
        )
    assert cfg.training == "foap"
    assert cfg.models.name == "foap"
    assert cfg.models.params.n_min == 10
