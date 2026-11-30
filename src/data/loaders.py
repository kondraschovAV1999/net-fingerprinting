"""Load a combined packet CSV into flow-level features + metadata."""

from __future__ import annotations

import logging

import pandas as pd

from data.flow_data import FlowData
from data_splitting.filter import cap_pcaps_per_app, filter_applications
from preprocessing.feature_extraction import make_extractor, prepare_packet_dataframe

logger = logging.getLogger(__name__)


def load_flow_data(config) -> FlowData:
    pkt_df = pd.read_csv(config.combined_csv)
    pkt_df = filter_applications(pkt_df, config.applications)
    pkt_df = cap_pcaps_per_app(pkt_df, getattr(config, "max_pcaps_per_app", None))
    pkt_df = prepare_packet_dataframe(pkt_df)

    flow_start = pkt_df.groupby("flow_id")["time"].min()

    prep = config.preprocessing
    extractor = make_extractor(
        feature_config=prep.feature_config,
        rate_interval=prep.rate_interval,
        interactive_bins=prep.interactive_bins,
    )
    X = extractor.transform(pkt_df)
    flow_meta = extractor.flow_meta.copy()
    flow_meta["flow_start"] = flow_start

    logger.info("Loaded %d flows, %d features", len(X), X.shape[1])
    return FlowData(X=X, y=flow_meta["application"], flow_meta=flow_meta)
