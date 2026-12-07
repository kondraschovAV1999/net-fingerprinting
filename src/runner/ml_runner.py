"""Classical (sklearn) model runner."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from data.flow_data import FlowData
from data_splitting.split import (
    cross_validate_by_pcap,
    leave_one_dataset_out,
    split_by_dataset,
    split_by_pcap,
    split_open_world,
)
from evaluation.metrics import compute_metrics, open_world_metrics
from runner.runner import RunResult, Runner, mlflow_run

import mlflow


class MLRunner(Runner):
    MODEL_TYPE = "ML"
    FRAMEWORK = "ml"

    @mlflow_run
    def run(self, data: FlowData) -> RunResult:
        le = LabelEncoder()
        y_enc = le.fit_transform(data.y.to_numpy())
        out_dir = self.output_dir()
        out_dir.mkdir(parents=True, exist_ok=True)

        ds = self.config.data_splitting
        if "unknown" in set(data.y):
            train_idx, val_idx, test_idx = split_open_world(
                data.flow_meta, ds.test_size, ds.val_size
            )
            rows, y_true, y_pred = self._run_open_world(
                data, le, y_enc, train_idx, val_idx, test_idx
            )
            test_index = test_idx
        elif ds.strategy == "leave_one_out":
            if ds.train_datasets is not None or ds.test_datasets is not None:
                train_val_idx, test_idx = split_by_dataset(
                    data.flow_meta, ds.train_datasets, ds.test_datasets
                )
                train_idx, val_idx = self._train_val_split(data, train_val_idx)
                rows, y_true, y_pred = self._run_holdout(
                    data, le, y_enc, train_idx, val_idx, test_idx
                )
                test_index = test_idx
            else:
                folds = leave_one_dataset_out(data.flow_meta, ds.loo_groups)
                rows, y_true, y_pred = self._run_cv(data, le, y_enc, folds)
                test_index = np.concatenate([te for _, _, te in folds])
        elif ds.strategy == "cross_validation":
            folds = cross_validate_by_pcap(data.flow_meta, ds.n_folds, ds.seed)
            rows, y_true, y_pred = self._run_cv(data, le, y_enc, folds)
            test_index = np.concatenate([te for _, _, te in folds])
        else:
            train_val_idx, test_idx = split_by_pcap(data.flow_meta, ds.test_size)
            train_idx, val_idx = self._train_val_split(data, train_val_idx)
            rows, y_true, y_pred = self._run_holdout(
                data, le, y_enc, train_idx, val_idx, test_idx
            )
            test_index = test_idx

        self._save_reports(y_true, y_pred, out_dir)
        out = pd.DataFrame(rows)
        out.to_csv(out_dir / "metrics.csv", index=False)
        return RunResult(
            metrics=out, y_true=y_true, y_pred=y_pred, test_index=test_index
        )

    def _train(self, X_train, y_train):
        model = self.model_factory()
        model.fit(X_train, y_train)
        return model

    def _predict(self, model, X, le):
        return le.inverse_transform(model.predict(X))

    def _evaluate(self, model, data, le, indices):
        pred = self._predict(model, data.X.iloc[indices], le)
        return compute_metrics(
            data.y.iloc[indices], pred, zero_division=self.config.zero_division
        )

    def _train_val_split(self, data, train_val_idx):
        ds = self.config.data_splitting
        sub = data.flow_meta.iloc[train_val_idx].reset_index(drop=True)
        tr_rel, val_rel = split_by_pcap(sub, ds.val_size)
        return train_val_idx[tr_rel], train_val_idx[val_rel]

    def _run_holdout(self, data, le, y_enc, train_idx, val_idx, test_idx):
        self._log_split_assignment(data, train_idx, val_idx, test_idx)
        model = self._train(data.X.iloc[train_idx], y_enc[train_idx])
        m_train = self._evaluate(model, data, le, train_idx)
        m_val = self._evaluate(model, data, le, val_idx)
        m_test = self._evaluate(model, data, le, test_idx)
        pred_test = self._predict(model, data.X.iloc[test_idx], le)
        mlflow.log_metrics({f"train_{k}": v for k, v in m_train.items()})
        mlflow.log_metrics({f"val_{k}": v for k, v in m_val.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in m_test.items()})
        rows = [
            {"model": self.model_name, "split": "train", **m_train},
            {"model": self.model_name, "split": "val", **m_val},
            {"model": self.model_name, "split": "test", **m_test},
        ]
        return rows, data.y.iloc[test_idx].to_numpy(), np.asarray(pred_test)

    def _run_open_world(self, data, le, y_enc, train_idx, val_idx, test_idx):
        self._log_split_assignment(data, train_idx, val_idx, test_idx)
        model = self._train(data.X.iloc[train_idx], y_enc[train_idx])
        m_train = self._evaluate(model, data, le, train_idx)
        m_val = self._evaluate(model, data, le, val_idx)
        pred_val = self._predict(model, data.X.iloc[val_idx], le)
        m_val.update(open_world_metrics(data.y.iloc[val_idx].to_numpy(), pred_val))
        pred_test = self._predict(model, data.X.iloc[test_idx], le)
        m_test = compute_metrics(
            data.y.iloc[test_idx], pred_test, zero_division=self.config.zero_division
        )
        m_test.update(open_world_metrics(data.y.iloc[test_idx].to_numpy(), pred_test))
        mlflow.log_metrics({f"train_{k}": v for k, v in m_train.items()})
        mlflow.log_metrics({f"val_{k}": v for k, v in m_val.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in m_test.items()})
        rows = [
            {"model": self.model_name, "split": "train", **m_train},
            {"model": self.model_name, "split": "val", **m_val},
            {"model": self.model_name, "split": "test", **m_test},
        ]
        return rows, data.y.iloc[test_idx].to_numpy(), np.asarray(pred_test)

    def _run_cv(self, data, le, y_enc, folds):
        per_fold = []
        rows = []
        y_true_pool = []
        y_pred_pool = []
        for name, train_idx, test_idx in folds:
            model = self._train(data.X.iloc[train_idx], y_enc[train_idx])
            m = self._evaluate(model, data, le, test_idx)
            pred = self._predict(model, data.X.iloc[test_idx], le)
            per_fold.append(m)
            rows.append({"model": self.model_name, "fold": name, **m})
            mlflow.log_metrics({f"fold_{name}_{k}": v for k, v in m.items()})
            y_true_pool.append(data.y.iloc[test_idx].to_numpy())
            y_pred_pool.append(np.asarray(pred))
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
        return rows, np.concatenate(y_true_pool), np.concatenate(y_pred_pool)
