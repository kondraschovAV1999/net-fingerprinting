from hydra import compose, initialize


def test_train_config_composes():
    with initialize(version_base=None, config_path="../config"):
        cfg = compose(config_name="train")
    assert cfg.models.name == "random_forest"
    assert cfg.models.params.n_estimators == 250
    assert cfg.dataset == "Qom"
    assert cfg.zero_division == 0
    assert cfg.base_output_folder == "output"
    assert cfg.data_splitting.seed == 42


def test_train_config_multirun_model_override():
    with initialize(version_base=None, config_path="../config"):
        cfg = compose(config_name="train", overrides=["models=ml/xgboost"])
    assert cfg.models.name == "xgboost"
