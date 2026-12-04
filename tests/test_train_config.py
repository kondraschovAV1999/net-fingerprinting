from utils.schema.train import TrainConfig


def test_train_config_defaults():
    cfg = TrainConfig()
    assert cfg.dataset == "Qom"
    assert cfg.models.name == "random_forest"
    assert cfg.models.params == {}
    assert cfg.zero_division == 0
    assert cfg.applications is None
    assert cfg.max_pcaps_per_app is None
    assert cfg.combined_csv == "data/processed/combined.csv"
    assert cfg.base_output_folder == "output"
    assert cfg.tracking_uri == "sqlite:///mlflow.db"
    assert cfg.autolog == "sklearn"


def test_model_spec_params_defaults_to_empty_dict():
    from utils.schema.models import ModelSpec

    assert ModelSpec(name="knn").params == {}


def test_train_config_objective_default():
    assert TrainConfig().objective == "macro_f1"
