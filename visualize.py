"""Visualize MLflow run metrics as PDF bar charts.

Usage: ``python visualize.py`` (composes ``config/visualization/default.yaml``)
or override, e.g.
``python visualize.py run_ids=[<id1>,<id2>] metrics=[test_macro_f1,test_accuracy]``.
"""

from __future__ import annotations

import hydra
from omegaconf import DictConfig, OmegaConf

from utils.schema.visualization import VisualizationConfig
from visualization.pipeline import run


def _build_config(cfg: DictConfig) -> VisualizationConfig:
    user_cfg = OmegaConf.create({k: v for k, v in cfg.items() if k != "hydra"})
    return OmegaConf.to_object(
        OmegaConf.merge(OmegaConf.structured(VisualizationConfig), user_cfg)
    )


@hydra.main(
    version_base=None,
    config_path="config/visualization",
    config_name="default",
)
def main(cfg: DictConfig) -> None:
    config = _build_config(cfg)
    written = run(config)
    for path in written:
        print(path)


if __name__ == "__main__":
    main()
