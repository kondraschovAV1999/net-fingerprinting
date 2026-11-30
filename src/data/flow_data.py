"""Shared in-memory flow data passed to runners."""

from dataclasses import dataclass

import pandas as pd


@dataclass
class FlowData:
    X: pd.DataFrame  # flow features (n_flows x n_features)
    y: pd.Series  # application label per flow
    flow_meta: pd.DataFrame  # file_source (trace), flow_start (t), application, capture_timestamp, dataset_name
