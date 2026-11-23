"""Train and evaluate a classical model on extracted flow features.

Usage: ``python train.py`` (composes ``config/train.yaml``) or override any
field, e.g. ``python train.py models=ml/xgboost`` or
``python train.py data_splitting.n_folds=5``.

Run multiple models with Hydra multirun:

    python train.py --multirun models=ml/random_forest,ml/xgboost,ml/lightgbm
"""

from __future__ import annotations

import logging

import hydra
from omegaconf import DictConfig, OmegaConf

from runner.runner import Runner
from utils.schema.train import TrainConfig

logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="config", config_name="train")
def main(cfg: DictConfig) -> None:
    schema = OmegaConf.structured(TrainConfig)
    user_cfg = OmegaConf.create({k: v for k, v in cfg.items() if k != "hydra"})
    config = OmegaConf.to_object(OmegaConf.merge(schema, user_cfg))

    resolved = OmegaConf.to_container(cfg, resolve=True)
    if isinstance(resolved, dict):
        resolved.pop("hydra", None)

    metrics = Runner(config).run(resolved_cfg=resolved)
    logger.info("Metrics:\n%s", metrics.to_string(index=False))


if __name__ == "__main__":
    main()
