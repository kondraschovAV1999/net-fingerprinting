"""Build models and runners by training type."""

from __future__ import annotations

from models.Neural import build_neural_model
from models.classical.classifiers import build_classifier
from models.foap import FOAP
from runner.foap_runner import FOAPRunner
from runner.ml_runner import MLRunner
from runner.nn_runner import NNRunner

_TYPES = ("ml", "nn", "foap")


def build_model(training, config, flow_data):
    if training == "ml":
        return build_classifier(config.models.name, config.models.params)
    if training == "foap":
        return FOAP(**dict(config.models.params or {}))
    if training == "nn":
        return build_neural_model(
            config.models.name,
            in_features=flow_data.X.shape[1],
            num_classes=flow_data.y.nunique(),
            params=config.models.params,
        )
    raise ValueError(f"Unknown training type {training!r}")


def make_model_factory(training, config, flow_data):
    def factory():
        return build_model(training, config, flow_data)

    return factory


def make_runner(training, config, model_factory):
    if training == "ml":
        return MLRunner(config, model_factory)
    if training == "nn":
        return NNRunner(config, model_factory)
    if training == "foap":
        return FOAPRunner(config, model_factory)
    raise ValueError(f"Unknown training type {training!r}")
