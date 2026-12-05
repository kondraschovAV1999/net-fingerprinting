import pandas as pd
import pytest

from visualization.plots import bar_chart


def test_bar_chart_writes_pdf(tmp_path):
    df = pd.DataFrame({"run_name": ["A-1", "B-2"], "test_accuracy": [0.9, 0.85]})
    out = tmp_path / "test_accuracy.pdf"
    result = bar_chart(df, "test_accuracy", out)
    assert result == out
    assert out.exists()
    assert out.stat().st_size > 0


def test_bar_chart_raises_on_empty(tmp_path):
    df = pd.DataFrame({"run_name": ["A-1"], "test_accuracy": [None]})
    with pytest.raises(ValueError):
        bar_chart(df, "test_accuracy", tmp_path / "x.pdf")
