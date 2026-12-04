"""Train and evaluate a model (ml | nn | foap) on extracted flow features.

Usage: ``python train.py`` (composes ``config/default.yaml``) or override, e.g.
``python train.py models=ml/xgboost``, ``python train.py training=nn models=nn/gru``.
"""

from __future__ import annotations

import logging

import hydra
from omegaconf import DictConfig, OmegaConf

from data.loaders import load_flow_data
from runner.factory import make_model_factory, make_runner
from runner.runner import extract_objective
from utils.schema.nn_train import NNTrainConfig
from utils.schema.train import TrainConfig

logger = logging.getLogger(__name__)


def _build_config(cfg: DictConfig):
    training = cfg.training
    schema = OmegaConf.structured(NNTrainConfig if training == "nn" else TrainConfig)
    user_cfg = OmegaConf.create(
        {k: v for k, v in cfg.items() if k not in ("hydra", "training")}
    )
    return training, OmegaConf.to_object(OmegaConf.merge(schema, user_cfg))


@hydra.main(version_base=None, config_path="config", config_name="default")
def main(cfg: DictConfig) -> float:
    training, config = _build_config(cfg)
    data = load_flow_data(config)
    model_factory = make_model_factory(training, config, data)
    runner = make_runner(training, config, model_factory)
    result = runner.run(data)
    value = extract_objective(result, config.objective)
    logger.info("Metrics:\n%s", result.metrics.to_string(index=False))
    return value


if __name__ == "__main__":
    main()
