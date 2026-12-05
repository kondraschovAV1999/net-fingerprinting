from utils.schema.visualization import VisualizationConfig


def test_visualization_config_defaults():
    cfg = VisualizationConfig()
    assert cfg.tracking_uri == "sqlite:///mlflow.db"
    assert cfg.experiment_name == "net-fingerprinting"
    assert cfg.run_names == []
    assert cfg.metrics == []
    assert cfg.base_output_dir == "output"
