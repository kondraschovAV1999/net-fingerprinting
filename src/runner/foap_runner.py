"""FOAP open-world runner (closed-world evaluation)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from data.flow_data import FlowData
from data_splitting.split import cross_validate_by_pcap, split_by_pcap
from evaluation.metrics import compute_metrics
from runner.runner import RunResult, Runner, mlflow_run

import mlflow


class FOAPRunner(Runner):
    MODEL_TYPE = "FOAP"
    FRAMEWORK = "foap"

    @mlflow_run
    def run(self, data: FlowData) -> RunResult:
        t = data.flow_meta["flow_start"].to_numpy()
        trace = data.flow_meta["file_source"].to_numpy()
        y = data.y.to_numpy()
        out_dir = self.output_dir()
        out_dir.mkdir(parents=True, exist_ok=True)

        ds = self.config.data_splitting
        if ds.n_folds is not None:
            folds = cross_validate_by_pcap(
                data.flow_meta, ds.n_folds, ds.dataset_scope, ds.seed
            )
            rows, y_true, y_pred = self._run_cv(data, y, t, trace, folds)
        else:
            train_idx, test_idx = split_by_pcap(
                data.flow_meta, ds.test_size, ds.dataset_scope
            )
            rows, y_true, y_pred = self._run_holdout(
                data, y, t, trace, train_idx, test_idx
            )

        self._save_reports(y_true, y_pred, out_dir)
        out = pd.DataFrame(rows)
        out.to_csv(out_dir / "metrics.csv", index=False)
        return RunResult(metrics=out, y_true=y_true, y_pred=y_pred)

    def _fit(self, X_train, y_train, t_train, trace_train):
        model = self.model_factory()
        model.fit(X_train, y_train, t_train, trace_train)
        return model

    def _predict(self, model, X, t, trace):
        idx = model.predict_scores(X, t, trace).argmax(axis=1)
        return model.apps_[idx]

    def _evaluate(self, model, data, y, t, trace, indices):
        pred = self._predict(
            model, data.X.iloc[indices].to_numpy(), t[indices], trace[indices]
        )
        return compute_metrics(
            y[indices], pred, zero_division=self.config.zero_division
        )

    def _run_holdout(self, data, y, t, trace, train_idx, test_idx):
        model = self._fit(
            data.X.iloc[train_idx].to_numpy(),
            y[train_idx],
            t[train_idx],
            trace[train_idx],
        )
        m_train = self._evaluate(model, data, y, t, trace, train_idx)
        m_test = self._evaluate(model, data, y, t, trace, test_idx)
        pred_test = self._predict(
            model, data.X.iloc[test_idx].to_numpy(), t[test_idx], trace[test_idx]
        )
        mlflow.log_metrics({f"train_{k}": v for k, v in m_train.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in m_test.items()})
        rows = [
            {"model": self.model_name, "split": "train", **m_train},
            {"model": self.model_name, "split": "test", **m_test},
        ]
        return rows, y[test_idx].tolist(), pred_test.tolist()

    def _run_cv(self, data, y, t, trace, folds):
        per_fold = []
        rows = []
        y_true_pool = []
        y_pred_pool = []
        for fold, (train_idx, test_idx) in enumerate(folds):
            model = self._fit(
                data.X.iloc[train_idx].to_numpy(),
                y[train_idx],
                t[train_idx],
                trace[train_idx],
            )
            m = self._evaluate(model, data, y, t, trace, test_idx)
            pred = self._predict(
                model, data.X.iloc[test_idx].to_numpy(), t[test_idx], trace[test_idx]
            )
            per_fold.append(m)
            rows.append({"model": self.model_name, "fold": fold, **m})
            mlflow.log_metrics({f"fold_{fold}_{k}": v for k, v in m.items()})
            y_true_pool.append(y[test_idx])
            y_pred_pool.append(pred)
        agg = pd.DataFrame(per_fold)
        means = agg.mean()
        stds = agg.std()
        rows.append(
            {
                "model": self.model_name,
                "fold": "mean",
                **{k: float(means[k]) for k in means.index},
            }
        )
        rows.append(
            {
                "model": self.model_name,
                "fold": "std",
                **{k: float(stds[k]) for k in stds.index},
            }
        )
        mlflow.log_metrics({f"mean_{k}": float(means[k]) for k in means.index})
        mlflow.log_metrics({f"std_{k}": float(stds[k]) for k in stds.index})
        return (
            rows,
            np.concatenate(y_true_pool).tolist(),
            np.concatenate(y_pred_pool).tolist(),
        )
