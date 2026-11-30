import pandas as pd

from runner.runner import RunResult, mlflow_run, Runner


class _DummyRunner(Runner):
    MODEL_TYPE = "TEST"
    FRAMEWORK = "ml"

    @mlflow_run
    def run(self, data) -> RunResult:
        return RunResult(
            metrics=pd.DataFrame([{"model": "m", "split": "test", "accuracy": 0.9}]),
            y_true=["a", "b"],
            y_pred=["a", "a"],
        )


def test_run_result_fields():
    r = RunResult(pd.DataFrame(), ["a"], ["b"])
    assert r.y_true == ["a"]
    assert r.y_pred == ["b"]


def test_runner_model_name_and_output_dir(tmp_path):
    from utils.schema.models import ModelSpec
    from utils.schema.train import TrainConfig

    cfg = TrainConfig(
        models=ModelSpec(name="knn"),
        base_output_folder=str(tmp_path / "out"),
        tracking_uri=f"sqlite:///{tmp_path}/mlflow.db",
    )
    r = _DummyRunner(cfg, model_factory=lambda: object())
    assert r.model_name == "knn"
    assert str(r.output_dir()).endswith("TEST" + "\\knn") or str(
        r.output_dir()
    ).endswith("TEST/knn")


def test_mlflow_run_writes_metadata(tmp_path):
    import json
    import mlflow
    from pathlib import Path
    from utils.schema.models import ModelSpec
    from utils.schema.train import TrainConfig

    cfg = TrainConfig(
        models=ModelSpec(name="knn"),
        base_output_folder=str(tmp_path / "out"),
        tracking_uri=f"sqlite:///{tmp_path}/mlflow.db",
    )
    r = _DummyRunner(cfg, model_factory=lambda: object())
    result = r.run(None)
    out = Path(cfg.base_output_folder) / "TEST" / "knn"
    assert (out / "metadata.json").exists()
    data = json.loads((out / "metadata.json").read_text())
    assert set(data) == {"mlflow_run_id", "timestamp", "config", "results"}
    assert result.metrics.iloc[0]["accuracy"] == 0.9
