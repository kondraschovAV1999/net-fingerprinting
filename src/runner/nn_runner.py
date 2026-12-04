"""Neural (Lightning) model runner."""

from __future__ import annotations

import pandas as pd
import pytorch_lightning as pl

from data.flow_data import FlowData
from data_splitting.split import leave_one_dataset_out, split_by_dataset
from evaluation.neural import confusion_matrix_figure, evaluate_splits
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
        if (
            ds.dataset_scope == "leave_one_out"
            and ds.test_datasets is None
            and ds.train_datasets is None
        ):
            folds = leave_one_dataset_out(data.flow_meta, ds.loo_groups)
            return self._run_lodo(data, folds)

        train_idx = test_idx = None
        if ds.dataset_scope == "leave_one_out":
            train_idx, test_idx = split_by_dataset(
                data.flow_meta, ds.train_datasets, ds.test_datasets
            )
        return self._run_single(data, train_idx, test_idx)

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
        mlflow.log_figure(
            confusion_matrix_figure(yt_test, yp_test), "confusion_matrix.png"
        )
        mlflow.log_artifact(str(out_dir / "confusion_matrix.csv"))
        return RunResult(metrics=out, y_true=yt_test, y_pred=yp_test)

    def _run_lodo(self, data, folds) -> RunResult:
        cfg = self.config
        per_fold = []
        rows = []
        y_true_pool = []
        y_pred_pool = []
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
        mlflow.log_figure(
            confusion_matrix_figure(y_true_pool, y_pred_pool), "confusion_matrix.png"
        )
        return RunResult(metrics=out, y_true=y_true_pool, y_pred=y_pred_pool)
