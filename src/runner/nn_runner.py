"""Neural (Lightning) model runner."""

from __future__ import annotations

import pandas as pd
import pytorch_lightning as pl

from data.flow_data import FlowData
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
        pl.seed_everything(cfg.data_splitting.seed, workers=True)

        dm = SequenceDataModule(cfg, data)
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
