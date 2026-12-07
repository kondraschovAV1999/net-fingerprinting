import pytest

from visualization.mlflow_data import fetch_runs, fetch_runs_by_tag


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


class _FakeExperiment:
    def __init__(self, experiment_id="exp-1"):
        self.experiment_id = experiment_id


class _FakeClient:
    def __init__(self, runs_by_name):
        self._runs = runs_by_name

    def get_experiment_by_name(self, experiment_name):
        return _FakeExperiment()

    def search_runs(self, experiment_ids, filter_string, output_format="pandas"):
        name = filter_string.split("'")[1]
        return self._runs.get(name, [])


def _patch(monkeypatch, client):
    import visualization.mlflow_data as mod

    monkeypatch.setattr(mod, "MlflowClient", lambda: client)
    monkeypatch.setattr(mod.mlflow, "set_tracking_uri", lambda uri: None)


def test_fetch_runs_builds_dataframe(monkeypatch):
    client = _FakeClient(
        {
            "foap-aaa": [
                _FakeRun("foap-aaa", {"test_accuracy": 0.9, "test_macro_f1": 0.8})
            ],
            "gru-bbb": [
                _FakeRun("gru-bbb", {"test_accuracy": 0.85, "test_macro_f1": 0.75})
            ],
        }
    )
    _patch(monkeypatch, client)

    df = fetch_runs(
        "sqlite:///x",
        "net-fingerprinting",
        ["foap-aaa", "gru-bbb"],
        ["test_accuracy", "test_macro_f1"],
    )

    assert list(df.columns) == ["model", "test_accuracy", "test_macro_f1"]
    assert df["model"].tolist() == ["foap", "gru"]
    assert df.loc[0, "test_accuracy"] == 0.9
    assert df.loc[1, "test_macro_f1"] == 0.75


def test_fetch_runs_skips_missing_run(monkeypatch):
    client = _FakeClient({"foap-aaa": [_FakeRun("foap-aaa", {"test_accuracy": 0.9})]})
    _patch(monkeypatch, client)

    df = fetch_runs(
        "sqlite:///x", "net-fingerprinting", ["foap-aaa", "missing"], ["test_accuracy"]
    )

    assert df["model"].tolist() == ["foap"]


def test_fetch_runs_missing_metric_is_nan(monkeypatch):
    client = _FakeClient({"foap-aaa": [_FakeRun("foap-aaa", {"test_accuracy": 0.9})]})
    _patch(monkeypatch, client)

    df = fetch_runs(
        "sqlite:///x",
        "net-fingerprinting",
        ["foap-aaa"],
        ["test_accuracy", "test_macro_f1"],
    )

    assert df["test_accuracy"].tolist() == [0.9]
    assert df["test_macro_f1"].isna().all()


def test_fetch_runs_uses_first_match_on_duplicate(monkeypatch):
    client = _FakeClient(
        {
            "foap-aaa": [
                _FakeRun("foap-aaa", {"test_accuracy": 0.9}),
                _FakeRun("foap-aaa", {"test_accuracy": 0.7}),
            ]
        }
    )
    _patch(monkeypatch, client)

    df = fetch_runs(
        "sqlite:///x", "net-fingerprinting", ["foap-aaa"], ["test_accuracy"]
    )

    assert df["test_accuracy"].tolist() == [0.9]


def test_fetch_runs_raises_on_duplicate_model_names(monkeypatch):
    client = _FakeClient(
        {
            "foap-aaa": [_FakeRun("foap-aaa", {"test_accuracy": 0.9})],
            "foap-bbb": [_FakeRun("foap-bbb", {"test_accuracy": 0.8})],
        }
    )
    _patch(monkeypatch, client)

    with pytest.raises(ValueError):
        fetch_runs(
            "sqlite:///x",
            "net-fingerprinting",
            ["foap-aaa", "foap-bbb"],
            ["test_accuracy"],
        )


def test_fetch_runs_raises_on_missing_experiment(monkeypatch):
    import visualization.mlflow_data as mod

    class _NoExpClient:
        def get_experiment_by_name(self, experiment_name):
            return None

    monkeypatch.setattr(mod, "MlflowClient", lambda: _NoExpClient())
    monkeypatch.setattr(mod.mlflow, "set_tracking_uri", lambda uri: None)

    with pytest.raises(ValueError):
        fetch_runs("sqlite:///x", "nope", ["foap-aaa"], ["test_accuracy"])


def test_fetch_runs_by_tag_builds_dataframe(monkeypatch):
    client = _FakeClient({"foap": [_FakeRun("foap-aaa", {"test_accuracy": 0.9})]})
    _patch(monkeypatch, client)

    df = fetch_runs_by_tag(
        "sqlite:///x", "net-fingerprinting", "framework=foap", ["test_accuracy"]
    )

    assert df["model"].tolist() == ["foap"]
    assert df["label"].tolist() == ["foap"]
    assert df["run_name"].tolist() == ["foap-aaa"]
    assert df["test_accuracy"].tolist() == [0.9]


def test_fetch_runs_by_tag_labels_duplicate_models_by_run_name(monkeypatch):
    client = _FakeClient(
        {
            "foap": [
                _FakeRun("foap-aaa", {"test_accuracy": 0.9}),
                _FakeRun("foap-bbb", {"test_accuracy": 0.8}),
            ]
        }
    )
    _patch(monkeypatch, client)

    df = fetch_runs_by_tag(
        "sqlite:///x", "net-fingerprinting", "framework=foap", ["test_accuracy"]
    )

    assert df["label"].tolist() == ["foap-aaa", "foap-bbb"]


def test_fetch_runs_by_tag_raises_on_bad_tag(monkeypatch):
    _patch(monkeypatch, _FakeClient({}))
    with pytest.raises(ValueError):
        fetch_runs_by_tag(
            "sqlite:///x", "net-fingerprinting", "nokey", ["test_accuracy"]
        )


def test_fetch_runs_by_tag_raises_on_no_matches(monkeypatch):
    _patch(monkeypatch, _FakeClient({}))
    with pytest.raises(ValueError):
        fetch_runs_by_tag(
            "sqlite:///x", "net-fingerprinting", "framework=foap", ["test_accuracy"]
        )
