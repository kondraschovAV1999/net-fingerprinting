import pandas as pd

from runner.runner import RunResult, extract_objective


def test_extract_objective_holdout_uses_val_row():
    m = pd.DataFrame(
        [
            {"model": "m", "split": "train", "macro_f1": 0.70},
            {"model": "m", "split": "val", "macro_f1": 0.82},
            {"model": "m", "split": "test", "macro_f1": 0.85},
        ]
    )
    result = RunResult(metrics=m, y_true=[], y_pred=[])
    assert extract_objective(result, "macro_f1") == 0.82


def test_extract_objective_cv_uses_mean_row():
    m = pd.DataFrame(
        [
            {"model": "m", "fold": 0, "macro_f1": 0.80},
            {"model": "m", "fold": 1, "macro_f1": 0.84},
            {"model": "m", "fold": "mean", "macro_f1": 0.82},
            {"model": "m", "fold": "std", "macro_f1": 0.02},
        ]
    )
    result = RunResult(metrics=m, y_true=[], y_pred=[])
    assert extract_objective(result, "macro_f1") == 0.82


def test_extract_objective_other_metric():
    m = pd.DataFrame([{"model": "m", "split": "val", "weighted_f1": 0.91}])
    result = RunResult(metrics=m, y_true=[], y_pred=[])
    assert extract_objective(result, "weighted_f1") == 0.91
