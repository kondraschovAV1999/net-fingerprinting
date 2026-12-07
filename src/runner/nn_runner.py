"""Neural (Lightning) model runner."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytorch_lightning as pl

from data.flow_data import FlowData
from data_splitting.split import (
    cross_validate_by_pcap,
    leave_one_dataset_out,
    split_by_dataset,
    split_open_world,
)
from evaluation.metrics import open_world_metrics
from evaluation.neural import evaluate_splits
from runner.runner import RunResult, Runner, mlflow_run
from utils.Lightning.LightningDataModule import SequenceDataModule
from utils.Lightning.LightningModule import SequenceLightningModule
from utils.Lightning.device import resolve_accelerator

import mlflow


class NNRunner(Runner):
    MODEL_TYPE = "NN"
    FRAMEWORK = "nn"

    @mlflow_run
    def run(self, data: FlowData) -> RunResult:
        cfg = self.config
        ds = cfg.data_splitting
        if "unknown" in set(data.y):
            train_idx, _val_idx, test_idx = split_open_world(
                data.flow_meta, ds.test_size, ds.val_size
            )
            return self._run_single(data, train_idx, test_idx)
        if ds.strategy == "leave_one_out":
            if ds.test_datasets is None and ds.train_datasets is None:
                return self._run_folds(
                    data, leave_one_dataset_out(data.flow_meta, ds.loo_groups)
                )
            train_idx, test_idx = split_by_dataset(
                data.flow_meta, ds.train_datasets, ds.test_datasets
            )
            return self._run_single(data, train_idx, test_idx)
        if ds.strategy == "cross_validation":
            return self._run_folds(
                data, cross_validate_by_pcap(data.flow_meta, ds.n_folds, ds.seed)
            )
        return self._run_single(data, None, None)

    def _run_single(self, data, train_idx, test_idx) -> RunResult:
        cfg = self.config
        pl.seed_everything(cfg.data_splitting.seed, workers=True)
        dm = SequenceDataModule(
            cfg, data, train_indices=train_idx, test_indices=test_idx
        )
        dm.setup("fit")
        model = self.model_factory()
        lit = SequenceLightningModule(model, cfg.learning_rate, cfg.weight_decay)
        accelerator, devices = resolve_accelerator(cfg.accelerator, cfg.devices)
        trainer = pl.Trainer(
            accelerator=accelerator,
            devices=devices,
            max_epochs=cfg.epochs,
            logger=False,
            enable_progress_bar=False,
            enable_checkpointing=False,
        )
        trainer.fit(lit, datamodule=dm)
        rows, yt_test, yp_test = evaluate_splits(
            self.model_name, lit.model, dm, cfg.zero_division
        )
        if "unknown" in set(yt_test):
            for row in rows:
                if row["split"] == "test":
                    row.update(open_world_metrics(yt_test, yp_test))
        out_dir = self.output_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        self._save_reports(yt_test, yp_test, out_dir)
        out = pd.DataFrame(rows)
        out.to_csv(out_dir / "metrics.csv", index=False)
        for row in rows:
            mlflow.log_metrics(
                {
                    f"{row['split']}_{k}": v
                    for k, v in row.items()
                    if k not in ("model", "split")
                }
            )
        return RunResult(
            metrics=out,
            y_true=yt_test,
            y_pred=yp_test,
            test_index=dm.test_window_index,
        )

    def _run_folds(self, data, folds) -> RunResult:
        cfg = self.config
        per_fold = []
        rows = []
        y_true_pool = []
        y_pred_pool = []
        test_index_pool = []
        for name, train_idx, test_idx in folds:
            pl.seed_everything(cfg.data_splitting.seed, workers=True)
            dm = SequenceDataModule(
                cfg, data, train_indices=train_idx, test_indices=test_idx
            )
            dm.setup("fit")
            model = self.model_factory()
            lit = SequenceLightningModule(model, cfg.learning_rate, cfg.weight_decay)
            accelerator, devices = resolve_accelerator(cfg.accelerator, cfg.devices)
            trainer = pl.Trainer(
                accelerator=accelerator,
                devices=devices,
                max_epochs=cfg.epochs,
                logger=False,
                enable_progress_bar=False,
                enable_checkpointing=False,
            )
            trainer.fit(lit, datamodule=dm)
            fold_rows, yt_test, yp_test = evaluate_splits(
                name, lit.model, dm, cfg.zero_division
            )
            test_row = next(r for r in fold_rows if r["split"] == "test")
            metrics = {k: v for k, v in test_row.items() if k not in ("model", "split")}
            per_fold.append(metrics)
            rows.append({"model": self.model_name, "fold": name, **metrics})
            mlflow.log_metrics({f"fold_{name}_{k}": v for k, v in metrics.items()})
            y_true_pool.extend(yt_test)
            y_pred_pool.extend(yp_test)
            test_index_pool.append(dm.test_window_index)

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

        out_dir = self.output_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        self._save_reports(y_true_pool, y_pred_pool, out_dir)
        out = pd.DataFrame(rows)
        out.to_csv(out_dir / "metrics.csv", index=False)
        return RunResult(
            metrics=out,
            y_true=y_true_pool,
            y_pred=y_pred_pool,
            test_index=np.concatenate(test_index_pool),
        )
