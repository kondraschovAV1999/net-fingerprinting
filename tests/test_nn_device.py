import pytest

from utils.Lightning.device import resolve_accelerator


def test_cpu():
    assert resolve_accelerator("cpu", "auto") == ("cpu", 1)


def test_auto_passthrough():
    assert resolve_accelerator("auto", "auto") == ("auto", "auto")


def test_gpu_when_available(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.device_count", lambda: 2)
    assert resolve_accelerator("gpu", "auto") == ("gpu", 2)


def test_gpu_explicit_devices(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    assert resolve_accelerator("gpu", 1) == ("gpu", 1)


def test_gpu_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    assert resolve_accelerator("gpu", "auto") == ("cpu", 1)


def test_unknown_accelerator_raises():
    with pytest.raises(ValueError, match="Unknown accelerator"):
        resolve_accelerator("tpu", "auto")
