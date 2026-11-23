"""Train a neural sequence model on extracted flow features.

Usage: ``python train_nn.py`` (composes ``config/nn_train.yaml``) or override
any field, e.g. ``python train_nn.py models=nn/lstm`` or
``python train_nn.py epochs=50 accelerator=cpu``.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import hydra
import mlflow
import pytorch_lightning as pl
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.loggers import MLFlowLogger

from models.Neural import build_neural_model
from tracking.experiment import _enable_autolog
from utils.Lightning.LightningDataModule import SequenceDataModule
from utils.Lightning.LightningModule import SequenceLightningModule
from utils.Lightning.device import resolve_accelerator
from utils.schema.nn_train import NNTrainConfig

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="config", config_name="nn_train")
def main(cfg: DictConfig) -> None:
    schema = OmegaConf.structured(NNTrainConfig)
    user_cfg = OmegaConf.create({k: v for k, v in cfg.items() if k != "hydra"})
    config = OmegaConf.to_object(OmegaConf.merge(schema, user_cfg))

    pl.seed_everything(config.data_splitting.seed, workers=True)

    datamodule = SequenceDataModule(config)
    datamodule.setup("fit")

    model = build_neural_model(
        config.models.name,
        in_features=datamodule.in_features,
        num_classes=datamodule.num_classes,
        params=config.models.params,
    )
    lit = SequenceLightningModule(model, config.learning_rate, config.weight_decay)

    mlflow.set_tracking_uri(config.tracking_uri)
    _enable_autolog(config.autolog)
    run = mlflow.start_run(run_name=config.models.name)
    run_id = run.info.run_id

    logger_ = MLFlowLogger(tracking_uri=config.tracking_uri, run_id=run_id)

    accelerator, devices = resolve_accelerator(config.accelerator, config.devices)
    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=devices,
        max_epochs=config.epochs,
        logger=logger_,
    )

    trainer.fit(lit, datamodule=datamodule)
    test_metrics = trainer.test(lit, datamodule=datamodule)

    out_dir = Path(config.base_output_folder) / "NN" / config.models.name
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved = OmegaConf.to_container(cfg, resolve=True)
    if isinstance(resolved, dict):
        resolved.pop("hydra", None)
    metadata = {
        "mlflow_run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": resolved,
        "results": test_metrics,
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )
    logger.info("Wrote metadata -> %s", out_dir / "metadata.json")

    mlflow.end_run()


if __name__ == "__main__":
    main()
