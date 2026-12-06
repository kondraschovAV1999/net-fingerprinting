import numpy as np
import pandas as pd
import pytest

from evaluation.bandwidth import link_speeds, metrics_by_group, speed_brackets
from evaluation.metrics import evaluate_metrics


@pytest.mark.parametrize("filename, down, up", [
    ("1723117813_Duolingo_22.66-12.56.pcap", 22.66, 12.56),  # Iraq
    ("1711364914_Google Drive_6.45_0.65.pcap", 6.45, 0.65),  # Qom-01: '_' between the speeds
    ("1714831372_Duolingo_5-0.53_.pcap", 5.0, 0.53),         # trailing '_', integer speed
    ("1722283057_LinkedIn_6.73-2.pcap", 6.73, 2.0),
    ("1714039150_Duolingo_.pcap", np.nan, np.nan),            # early Tehran 1: no speed recorded
])
def test_link_speeds_reads_each_filename_variant(filename, down, up):
    speeds = link_speeds(pd.Series([filename]))
    np.testing.assert_array_equal(speeds.iloc[0].to_numpy(), [down, up])
    assert list(speeds.columns) == ["download_speed", "upload_speed"]


def test_link_speeds_keeps_the_index():
    files = pd.Series(["1_A_1-2.pcap", "2_B_.pcap"], index=["flow_a", "flow_b"])
    assert list(link_speeds(files).index) == ["flow_a", "flow_b"]


def test_speed_brackets_include_their_lower_edge():
    brackets = speed_brackets([3.09, 9.99, 10.0, 19.99, 20.0, 25.33, np.nan])
    assert brackets.cat.ordered
    assert list(brackets.cat.categories) == ["<10 Mbps", "10-20 Mbps", ">=20 Mbps"]
    assert brackets.tolist()[:6] == ["<10 Mbps", "<10 Mbps", "10-20 Mbps", "10-20 Mbps", ">=20 Mbps", ">=20 Mbps"]
    assert pd.isna(brackets.iloc[6])


def test_speed_brackets_custom_edges():
    brackets = speed_brackets(pd.Series([5.0, 7.5, 12.0, 30.0], index=list("wxyz")), edges=(6, 10, 15))
    assert list(brackets.cat.categories) == ["<6 Mbps", "6-10 Mbps", "10-15 Mbps", ">=15 Mbps"]
    assert brackets.to_dict() == {"w": "<6 Mbps", "x": "6-10 Mbps", "y": "10-15 Mbps", "z": ">=15 Mbps"}


@pytest.mark.parametrize("edges", [(), (20, 10), (10, 10)])
def test_speed_brackets_reject_bad_edges(edges):
    with pytest.raises(ValueError):
        speed_brackets([1.0], edges=edges)


def test_metrics_by_group_matches_evaluate_metrics_on_each_group():
    class_names = ["A", "B"]
    y_true = np.array([0, 1, 0, 1, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1, 0, 0, 0])
    groups = speed_brackets([25, 25, 5, 5, 5, 12, np.nan])  # fastest bracket listed first
    pcaps = ["p1", "p1", "p2", "p3", "p3", "p4", "p5"]

    table = metrics_by_group(y_true, y_pred, groups, class_names, pcaps=pcaps)

    assert list(table.index) == ["<10 Mbps", "10-20 Mbps", ">=20 Mbps"]  # category order; NaN dropped
    assert table["flows"].tolist() == [3, 1, 2]
    assert table["pcaps"].tolist() == [2, 1, 1]
    slow = evaluate_metrics(y_true=y_true[2:5], y_pred=y_pred[2:5], class_names=class_names)
    assert table.loc["<10 Mbps", "f1_macro"] == pytest.approx(slow["f1_macro"])
    assert table.loc["<10 Mbps", "f1_B"] == pytest.approx(slow["per_class"].loc["B", "f1"])
    assert table.loc[">=20 Mbps", "accuracy"] == 1.0


def test_metrics_by_group_counts_unknown_predictions_as_wrong():
    table = metrics_by_group([0, 1, 0, 1], [0, 1, -1, -1], ["g"] * 4, ["A", "B"])
    assert table.loc["g", "accuracy"] == 0.5
    assert table.loc["g", "f1_macro"] == pytest.approx(2 / 3)
