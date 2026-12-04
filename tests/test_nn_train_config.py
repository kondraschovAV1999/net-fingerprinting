from utils.schema.nn_train import NNTrainConfig


def test_defaults():
    cfg = NNTrainConfig()
    assert cfg.dataset == "Qom"
    assert cfg.models.name == "cnn1d"
    assert cfg.seq_len == 64
    assert cfg.stride_pct == 50
    assert cfg.val_size == 0.15
    assert cfg.batch_size == 32
    assert cfg.epochs == 20
    assert cfg.learning_rate == 1e-3
    assert cfg.weight_decay == 1e-4
    assert cfg.num_workers == 0
    assert cfg.zero_division == 0
    assert cfg.accelerator == "gpu"
    assert cfg.devices == "auto"
    assert cfg.combined_csv == "data/processed/combined.csv"
    assert cfg.base_output_folder == "output"
    assert cfg.tracking_uri == "sqlite:///mlflow.db"
    assert cfg.autolog == "pytorch"
    assert cfg.applications is None


def test_nn_train_config_objective_default():
    from utils.schema.nn_train import NNTrainConfig

    assert NNTrainConfig().objective == "macro_f1"
