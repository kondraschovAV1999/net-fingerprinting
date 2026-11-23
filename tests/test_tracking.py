import json
from pathlib import Path

import mlflow
import pytest
from mlflow.tracking import MlflowClient

from tracking import experiment
from tracking.experiment import ExperimentTracker
from utils.schema.data_splitting import DataSplittingConfig
from utils.schema.train import TrainConfig


def _config(tmp_path):
    return TrainConfig(
        dataset="Qom",
        applications=["Youtube", "Spotify"],
        data_splitting=DataSplittingConfig(n_folds=3),
        base_output_folder=str(tmp_path / "out"),
        tracking_uri=f"sqlite:///{tmp_path}/mlflow.db",
    )


def test_write_metadata_shape(tmp_path):
    cfg = _config(tmp_path)
    out = Path(cfg.base_output_folder) / "ML" / cfg.models.name
    out.mkdir(parents=True, exist_ok=True)

    tracker = ExperimentTracker(cfg, out)
    tracker.write_metadata(
        {"dataset": "Qom"}, [{"model": "decision_tree", "accuracy": 0.9}]
    )

    data = json.loads((out / "metadata.json").read_text())
    assert set(data) == {"mlflow_run_id", "timestamp", "config", "results"}
    assert data["config"] == {"dataset": "Qom"}
    assert data["results"] == [{"model": "decision_tree", "accuracy": 0.9}]


def test_start_logs_parameters(tmp_path):
    cfg = _config(tmp_path)
    out = Path(cfg.base_output_folder) / "ML" / cfg.models.name
    out.mkdir(parents=True, exist_ok=True)

    tracker = ExperimentTracker(cfg, out)
    tracker.start()
    try:
        run_id = tracker.run_id
        assert run_id is not None
        params = MlflowClient().get_run(run_id).data.params
        assert params["dataset"] == "Qom"
        assert params["model"] == "random_forest"
        assert params["applications"] == "Youtube,Spotify"
        assert params["seed"] == "42"
        assert params["test_size"] == "0.15"
        assert params["n_folds"] == "3"
        assert params["framework"] == "ml"
    finally:
        mlflow.end_run()


class _FakeAutolog:
    def __init__(self, calls):
        self._calls = calls

    def autolog(self):
        self._calls.append(True)


def test_enable_autolog_unknown_flavor_raises():
    with pytest.raises(ValueError, match="Unknown autolog flavor"):
        experiment._enable_autolog("nope")


def test_enable_autolog_all_calls_global(monkeypatch):
    called = []
    monkeypatch.setattr(experiment.mlflow, "autolog", lambda: called.append(True))
    experiment._enable_autolog("all")
    assert called == [True]


def test_enable_autolog_flavor_uses_submodule(monkeypatch):
    called = []
    monkeypatch.setattr(experiment.mlflow, "pytorch", _FakeAutolog(called))
    experiment._enable_autolog("pytorch")
    assert called == [True]
