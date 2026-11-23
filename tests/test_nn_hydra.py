from hydra import compose, initialize


def test_nn_train_composes():
    with initialize(version_base=None, config_path="../config"):
        cfg = compose(config_name="nn_train")
    assert cfg.models.name == "cnn1d"
    assert cfg.seq_len == 64
    assert cfg.stride_pct == 50
    assert cfg.val_size == 0.15
    assert cfg.batch_size == 32
    assert cfg.epochs == 20
    assert cfg.accelerator == "gpu"
    assert cfg.autolog == "pytorch"
    assert cfg.tracking_uri == "sqlite:///mlflow.db"
    assert cfg.data_splitting.seed == 42


def test_nn_train_model_override():
    with initialize(version_base=None, config_path="../config"):
        cfg = compose(config_name="nn_train", overrides=["models=nn/lstm"])
    assert cfg.models.name == "lstm"
    assert cfg.models.params.hidden_size == 128
