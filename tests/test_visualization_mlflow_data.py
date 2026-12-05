import pandas as pd
from mlflow.exceptions import MlflowException

from visualization.mlflow_data import fetch_runs


class _FakeInfo:
    def __init__(self, run_name):
        self.run_name = run_name


class _FakeData:
    def __init__(self, metrics):
        self.metrics = metrics


class _FakeRun:
    def __init__(self, run_name, metrics):
        self.info = _FakeInfo(run_name)
        self.data = _FakeData(metrics)


class _FakeClient:
    def __init__(self, runs):
        self._runs = runs

    def get_run(self, run_id):
        if run_id not in self._runs:
            raise MlflowException("Run not found")
        return self._runs[run_id]


def _patch(monkeypatch, client):
    import visualization.mlflow_data as mod

    monkeypatch.setattr(mod, "MlflowClient", lambda: client)
    monkeypatch.setattr(mod.mlflow, "set_tracking_uri", lambda uri: None)


def test_fetch_runs_builds_dataframe(monkeypatch):
    client = _FakeClient(
        {
            "r1": _FakeRun("A-1", {"test_accuracy": 0.9, "test_macro_f1": 0.8}),
            "r2": _FakeRun("B-2", {"test_accuracy": 0.85, "test_macro_f1": 0.75}),
        }
    )
    _patch(monkeypatch, client)

    df = fetch_runs("sqlite:///x", ["r1", "r2"], ["test_accuracy", "test_macro_f1"])

    assert list(df.columns) == ["run_name", "run_id", "test_accuracy", "test_macro_f1"]
    assert df["run_name"].tolist() == ["A-1", "B-2"]
    assert df.loc[0, "test_accuracy"] == 0.9
    assert df.loc[1, "test_macro_f1"] == 0.75


def test_fetch_runs_skips_missing_run(monkeypatch):
    client = _FakeClient({"r1": _FakeRun("A-1", {"test_accuracy": 0.9})})
    _patch(monkeypatch, client)

    df = fetch_runs("sqlite:///x", ["r1", "missing"], ["test_accuracy"])

    assert df["run_name"].tolist() == ["A-1"]
    assert df["run_id"].tolist() == ["r1"]


def test_fetch_runs_missing_metric_is_nan(monkeypatch):
    client = _FakeClient({"r1": _FakeRun("A-1", {"test_accuracy": 0.9})})
    _patch(monkeypatch, client)

    df = fetch_runs("sqlite:///x", ["r1"], ["test_accuracy", "test_macro_f1"])

    assert df["test_accuracy"].tolist() == [0.9]
    assert df["test_macro_f1"].isna().all()
