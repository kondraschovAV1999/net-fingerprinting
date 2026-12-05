import pandas as pd
import pytest

from utils.schema.visualization import VisualizationConfig
from visualization.pipeline import run


def test_run_raises_on_empty_run_names():
    cfg = VisualizationConfig(run_names=[], metrics=["test_accuracy"])
    with pytest.raises(ValueError):
        run(cfg)


def test_run_raises_on_empty_metrics():
    cfg = VisualizationConfig(run_names=["A-1"], metrics=[])
    with pytest.raises(ValueError):
        run(cfg)


def test_run_writes_figures(monkeypatch, tmp_path):
    import visualization.pipeline as pipe

    df = pd.DataFrame({"run_name": ["A-1"], "test_accuracy": [0.9]})
    monkeypatch.setattr(pipe, "fetch_runs", lambda uri, exp, names, metrics: df)

    written = []
    monkeypatch.setattr(
        pipe,
        "bar_chart",
        lambda df, metric, out: written.append(out) or out,
    )

    cfg = VisualizationConfig(
        run_names=["A-1"], metrics=["test_accuracy"], base_output_dir=str(tmp_path)
    )
    out = run(cfg)

    expected = tmp_path / "net-fingerprinting" / "figures" / "test_accuracy.pdf"
    assert written == [expected]
    assert out == [expected]
