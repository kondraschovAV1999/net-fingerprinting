import pytest

from visualization.ieee_style import figure_size


def test_figure_size_single():
    w, h = figure_size("single", aspect=0.7)
    assert w == 3.5
    assert h == pytest.approx(3.5 * 0.7)


def test_figure_size_double():
    w, h = figure_size("double", aspect=0.5)
    assert w == 7.16
    assert h == pytest.approx(7.16 * 0.5)


def test_figure_size_rejects_unknown_width():
    with pytest.raises(ValueError):
        figure_size("bogus")
