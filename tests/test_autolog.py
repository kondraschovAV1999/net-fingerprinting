import pytest

from tracking import experiment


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
