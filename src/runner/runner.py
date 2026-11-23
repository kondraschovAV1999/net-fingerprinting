"""Generic training-run orchestrator."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from data_splitting.filter import cap_pcaps_per_app, filter_applications
from data_splitting.split import cross_validate_by_pcap, split_by_pcap
from evaluation.metrics import (
    compute_metrics,
    confusion_matrix_dataframe,
    full_report,
    report_to_dataframe,
)
from models.classical.classifiers import build_classifier
from preprocessing.feature_extraction import make_extractor, prepare_packet_dataframe
from tracking.experiment import ExperimentTracker
from utils.schema.train import TrainConfig

logger = logging.getLogger(__name__)

MODEL_TYPE = "ML"


@dataclass
class LoadedData:
    X: pd.DataFrame
    y: pd.Series
    flow_meta: pd.DataFrame
    le: LabelEncoder
    y_enc: np.ndarray


class Runner:
    """Orchestrate load_data -> split -> train_model -> evaluate_model."""

    def __init__(self, config: TrainConfig) -> None:
        self.config = config

    @property
    def model_name(self) -> str:
        return self.config.models.name

    def output_dir(self) -> Path:
        return Path(self.config.base_output_folder) / MODEL_TYPE / self.model_name

    def load_data(self) -> LoadedData:
        cfg = self.config
        pkt_df = pd.read_csv(cfg.combined_csv)
        pkt_df = filter_applications(pkt_df, cfg.applications)
        pkt_df = cap_pcaps_per_app(pkt_df, cfg.max_pcaps_per_app)
        pkt_df = prepare_packet_dataframe(pkt_df)

        prep = cfg.preprocessing
        extractor = make_extractor(
            feature_config=prep.feature_config,
            rate_interval=prep.rate_interval,
            interactive_bins=prep.interactive_bins,
        )
        X = extractor.transform(pkt_df)
        flow_meta = extractor.flow_meta
        y = flow_meta["application"]

        le = LabelEncoder()
        y_enc = le.fit_transform(y.to_numpy())

        logger.info(
            "Loaded %d flows, %d features, %d applications",
            len(X),
            X.shape[1],
            le.classes_.size,
        )
        return LoadedData(X=X, y=y, flow_meta=flow_meta, le=le, y_enc=y_enc)

    def train_model(
        self,
        model_name: str,
        params: dict[str, Any],
        X_train: pd.DataFrame,
        y_train: Any,
    ):
        clf = build_classifier(model_name, params)
        clf.fit(X_train, y_train)
        return clf

    def _predict(self, model, X: pd.DataFrame, le: LabelEncoder) -> np.ndarray:
        return le.inverse_transform(model.predict(X))

    def evaluate_model(
        self,
        model,
        X: pd.DataFrame,
        y: pd.Series,
        le: LabelEncoder,
        indices: np.ndarray,
    ) -> dict[str, float]:
        pred = self._predict(model, X.iloc[indices], le)
        return compute_metrics(
            y.iloc[indices], pred, zero_division=self.config.zero_division
        )

    def run(self, resolved_cfg: dict[str, Any] | None = None) -> pd.DataFrame:
        data = self.load_data()
        cfg = self.config
        ds = cfg.data_splitting
        out_dir = self.output_dir()
        out_dir.mkdir(parents=True, exist_ok=True)

        tracker = ExperimentTracker(cfg, out_dir)
        tracker.start()

        if ds.n_folds is not None:
            folds = cross_validate_by_pcap(
                data.flow_meta, ds.n_folds, ds.dataset_scope, ds.seed
            )
            rows, y_true, y_pred = self._run_cv(data, folds, tracker)
        else:
            train_idx, test_idx = split_by_pcap(
                data.flow_meta, ds.test_size, ds.dataset_scope
            )
            rows, y_true, y_pred = self._run_holdout(data, train_idx, test_idx, tracker)

        self._save_reports(y_true, y_pred, out_dir)
        tracker.log_confusion_matrix(y_true, y_pred)

        out = pd.DataFrame(rows)
        out.to_csv(out_dir / "metrics.csv", index=False)

        metadata_cfg = resolved_cfg if resolved_cfg is not None else asdict(cfg)
        tracker.finish(metadata_cfg, rows)
        logger.info("Run complete; metrics -> %s", out_dir / "metrics.csv")
        return out

    def _run_holdout(self, data, train_idx, test_idx, tracker):
        cfg = self.config
        clf = self.train_model(
            self.model_name,
            cfg.models.params,
            data.X.iloc[train_idx],
            data.y_enc[train_idx],
        )
        m_train = self.evaluate_model(clf, data.X, data.y, data.le, train_idx)
        m_test = self.evaluate_model(clf, data.X, data.y, data.le, test_idx)
        pred_test = self._predict(clf, data.X.iloc[test_idx], data.le)

        tracker.log_metrics({f"train_{k}": v for k, v in m_train.items()})
        tracker.log_metrics({f"test_{k}": v for k, v in m_test.items()})

        rows = [
            {"model": self.model_name, "split": "train", **m_train},
            {"model": self.model_name, "split": "test", **m_test},
        ]
        return rows, data.y.iloc[test_idx].to_numpy(), np.asarray(pred_test)

    def _run_cv(self, data, folds, tracker):
        cfg = self.config
        per_fold: list[dict] = []
        rows: list[dict] = []
        y_true_pool: list[np.ndarray] = []
        y_pred_pool: list[np.ndarray] = []

        for fold, (train_idx, test_idx) in enumerate(folds):
            clf = self.train_model(
                self.model_name,
                cfg.models.params,
                data.X.iloc[train_idx],
                data.y_enc[train_idx],
            )
            m = self.evaluate_model(clf, data.X, data.y, data.le, test_idx)
            pred = self._predict(clf, data.X.iloc[test_idx], data.le)

            per_fold.append(m)
            rows.append({"model": self.model_name, "fold": fold, **m})
            tracker.log_metrics({f"fold_{fold}_{k}": v for k, v in m.items()})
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
        tracker.log_metrics({f"mean_{k}": float(means[k]) for k in means.index})
        tracker.log_metrics({f"std_{k}": float(stds[k]) for k in stds.index})

        y_true = np.concatenate(y_true_pool)
        y_pred = np.concatenate(y_pred_pool)
        return rows, y_true, y_pred

    def _save_reports(self, y_true, y_pred, out_dir: Path) -> None:
        report_to_dataframe(
            full_report(y_true, y_pred, zero_division=self.config.zero_division)
        ).to_csv(out_dir / "classification_report.csv", index=False)
        confusion_matrix_dataframe(y_true, y_pred).to_csv(
            out_dir / "confusion_matrix.csv"
        )
