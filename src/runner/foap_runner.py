"""FOAP open-world runner (closed-world evaluation)."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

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

logger = logging.getLogger(__name__)


class FOAPRunner(Runner):
    MODEL_TYPE = "FOAP"
    FRAMEWORK = "foap"

    @mlflow_run
    def run(self, data: FlowData) -> RunResult:
        t = data.flow_meta["flow_start"].to_numpy()
        # Trace = capture session, not individual pcap: FOAP's bilevel model and
        # segmentation compare each flow with its neighbours in the same session.
        trace = (
            data.flow_meta["session"].to_numpy()
            if "session" in data.flow_meta.columns
            else data.flow_meta["file_source"].to_numpy()
        )
        y = data.y.to_numpy()
        out_dir = self.output_dir()
        out_dir.mkdir(parents=True, exist_ok=True)

        ds = self.config.data_splitting
        if "unknown" in set(data.y):
            train_idx, val_idx, test_idx = split_open_world(
                data.flow_meta, ds.test_size, ds.val_size
            )
            rows, y_true, y_pred = self._run_open_world(
                data, y, t, trace, train_idx, val_idx, test_idx
            )
            test_index = test_idx
        elif ds.strategy == "leave_one_out":
            if ds.train_datasets is not None or ds.test_datasets is not None:
                train_val_idx, test_idx = split_by_dataset(
                    data.flow_meta, ds.train_datasets, ds.test_datasets
                )
                train_idx, val_idx = self._train_val_split(data, train_val_idx)
                rows, y_true, y_pred = self._run_holdout(
                    data, y, t, trace, train_idx, val_idx, test_idx
                )
                test_index = test_idx
            else:
                folds = leave_one_dataset_out(data.flow_meta, ds.loo_groups)
                rows, y_true, y_pred = self._run_cv(data, y, t, trace, folds)
                test_index = np.concatenate([te for _, _, te in folds])
        elif ds.strategy == "cross_validation":
            folds = cross_validate_by_pcap(data.flow_meta, ds.n_folds, ds.seed)
            rows, y_true, y_pred = self._run_cv(data, y, t, trace, folds)
            test_index = np.concatenate([te for _, _, te in folds])
        else:
            train_val_idx, test_idx = split_by_pcap(data.flow_meta, ds.test_size)
            train_idx, val_idx = self._train_val_split(data, train_val_idx)
            rows, y_true, y_pred = self._run_holdout(
                data, y, t, trace, train_idx, val_idx, test_idx
            )
            test_index = test_idx

        self._save_reports(y_true, y_pred, out_dir)
        out = pd.DataFrame(rows)
        out.to_csv(out_dir / "metrics.csv", index=False)
        return RunResult(
            metrics=out, y_true=y_true, y_pred=y_pred, test_index=test_index
        )

    def _fit(self, X_train, y_train, t_train, trace_train):
        model = self.model_factory()
        model.fit(X_train, y_train, t_train, trace_train)
        return model

    def _predict(self, model, X, t, trace):
        scores = model.predict_scores(X, t, trace, filtering=self.config.filtering)
        best = scores.argmax(axis=1)
        labels = model.apps_[best].astype(object)
        labels[scores.max(axis=1) <= model.threshold] = "unknown"
        return labels

    @staticmethod
    def _log_patterns(model, prefix: str = "") -> dict[str, int]:
        """Log per-app flow-pattern counts to MLflow (over-segmentation check)."""
        tag = f"{prefix}_" if prefix else ""
        metrics = {
            f"{tag}n_patterns_{str(app).replace(' ', '_')}": int(
                model.models_[app]["n_patterns"]
            )
            for app in model.apps_
        }
        mlflow.log_metrics(metrics)
        logger.info("FOAP patterns (%s): %s", prefix or "model", metrics)
        return metrics

    @staticmethod
    def _per_app_accuracy(y_true, y_pred) -> dict[str, float]:
        """Per-app recall — flags which app(s) a fold's model gets wrong."""
        out = {}
        for label in sorted(set(y_true)):
            mask = y_true == label
            if mask.any():
                out[f"acc_{str(label).replace(' ', '_')}"] = float(
                    (np.asarray(y_pred)[mask] == label).mean()
                )
        return out

    def _evaluate(self, model, data, y, t, trace, indices):
        pred = self._predict(
            model, data.X.iloc[indices].to_numpy(), t[indices], trace[indices]
        )
        metrics = compute_metrics(
            y[indices], pred, zero_division=self.config.zero_division
        )
        metrics["rejection_rate"] = float((pred == "unknown").mean())
        return metrics

    def _log_test_composition(self, data, indices, fold: str) -> None:
        """Log true label of each test pcap — isolates a bad/mislabeled pcap."""
        meta = data.flow_meta.iloc[indices]
        per_pcap = meta.groupby("file_source")["application"].agg(
            lambda s: ",".join(sorted(set(s)))
        )
        logger.info("fold %s test pcaps: %s", fold, per_pcap.to_dict())

    def _train_val_split(self, data, train_val_idx):
        ds = self.config.data_splitting
        sub = data.flow_meta.iloc[train_val_idx].reset_index(drop=True)
        tr_rel, val_rel = split_by_pcap(sub, ds.val_size)
        return train_val_idx[tr_rel], train_val_idx[val_rel]

    def _run_holdout(self, data, y, t, trace, train_idx, val_idx, test_idx):
        self._log_split_assignment(data, train_idx, val_idx, test_idx)
        model = self._fit(
            data.X.iloc[train_idx].to_numpy(),
            y[train_idx],
            t[train_idx],
            trace[train_idx],
        )
        self._log_patterns(model)
        m_train = self._evaluate(model, data, y, t, trace, train_idx)
        m_val = self._evaluate(model, data, y, t, trace, val_idx)
        m_test = self._evaluate(model, data, y, t, trace, test_idx)
        pred_test = self._predict(
            model, data.X.iloc[test_idx].to_numpy(), t[test_idx], trace[test_idx]
        )
        mlflow.log_metrics({f"train_{k}": v for k, v in m_train.items()})
        mlflow.log_metrics({f"val_{k}": v for k, v in m_val.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in m_test.items()})
        rows = [
            {"model": self.model_name, "split": "train", **m_train},
            {"model": self.model_name, "split": "val", **m_val},
            {"model": self.model_name, "split": "test", **m_test},
        ]
        return rows, y[test_idx].tolist(), pred_test.tolist()

    def _run_open_world(self, data, y, t, trace, train_idx, val_idx, test_idx):
        self._log_split_assignment(data, train_idx, val_idx, test_idx)
        model = self._fit(
            data.X.iloc[train_idx].to_numpy(),
            y[train_idx],
            t[train_idx],
            trace[train_idx],
        )
        self._log_patterns(model)
        m_train = self._evaluate(model, data, y, t, trace, train_idx)
        m_val = self._evaluate(model, data, y, t, trace, val_idx)
        pred_val = self._predict(
            model, data.X.iloc[val_idx].to_numpy(), t[val_idx], trace[val_idx]
        )
        m_val.update(open_world_metrics(y[val_idx], pred_val))
        m_test = self._evaluate(model, data, y, t, trace, test_idx)
        pred_test = self._predict(
            model, data.X.iloc[test_idx].to_numpy(), t[test_idx], trace[test_idx]
        )
        m_test.update(open_world_metrics(y[test_idx], pred_test))
        mlflow.log_metrics({f"train_{k}": v for k, v in m_train.items()})
        mlflow.log_metrics({f"val_{k}": v for k, v in m_val.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in m_test.items()})
        rows = [
            {"model": self.model_name, "split": "train", **m_train},
            {"model": self.model_name, "split": "val", **m_val},
            {"model": self.model_name, "split": "test", **m_test},
        ]
        return rows, y[test_idx].tolist(), pred_test.tolist()

    def _run_cv(self, data, y, t, trace, folds):
        per_fold = []
        rows = []
        y_true_pool = []
        y_pred_pool = []
        for name, train_idx, test_idx in folds:
            model = self._fit(
                data.X.iloc[train_idx].to_numpy(),
                y[train_idx],
                t[train_idx],
                trace[train_idx],
            )
            self._log_patterns(model, prefix=f"fold_{name}")
            m = self._evaluate(model, data, y, t, trace, test_idx)
            pred = self._predict(
                model, data.X.iloc[test_idx].to_numpy(), t[test_idx], trace[test_idx]
            )
            per_fold.append(m)
            rows.append({"model": self.model_name, "fold": name, **m})
            mlflow.log_metrics({f"fold_{name}_{k}": v for k, v in m.items()})
            acc_by_app = self._per_app_accuracy(y[test_idx], pred)
            mlflow.log_metrics({f"fold_{name}_{k}": v for k, v in acc_by_app.items()})
            logger.info("fold %s per-app accuracy: %s", name, acc_by_app)
            self._log_test_composition(data, test_idx, name)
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
