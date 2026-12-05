"""Data loading and feature configuration for Stage 3."""
from pathlib import Path

import numpy as np
import pandas as pd

FACTOR_NAMES = (
    "inflation", "unemployment", "gdp", "housing", "stock_market", "bond_yield"
)
PREVIOUS_DECISION_FEATURES = ("prev_rate", "days_since_prev")
COMMUNICATION_COLUMNS = ("has_speeches",)


def load_decisions(data_dir):
    """Load decisions from the composite dataset and check required fields."""
    path = Path(data_dir) / "composite_dataset.csv"
    frame = pd.read_csv(path)
    required = {"date", "central_bank", "prev_rate", "days_since_prev", "target", "target_id"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    frame["central_bank"] = frame["central_bank"].astype(str)
    labels = {"decrease": 0, "maintain": 1, "increase": 2}
    mapped = frame["target"].map(labels)
    if mapped.notna().any():
        frame["target_id"] = mapped.fillna(frame["target_id"]).astype(int)
    frame["target_id"] = pd.to_numeric(frame["target_id"], errors="raise").astype(int)
    if not set(frame["target_id"].unique()).issubset({0, 1, 2}):
        raise ValueError("target_id must encode decrease/maintain/increase as 0/1/2")
    if frame.duplicated(["date", "central_bank"]).any():
        raise ValueError("composite_dataset.csv must have one row per date and central_bank")
    return frame.sort_values(["central_bank", "date"]).reset_index(drop=True)


def factor_features(frame, factor):
    """Return a factor's trend columns, supporting both current and legacy schemas."""
    columns = [
        name for name in frame.columns
        if name == factor or name.startswith(f"{factor}_")
    ]
    if not columns:
        raise ValueError(f"No trend features found for factor {factor!r}")
    return columns


def load_communication_features(path):
    """Load one row per decision's extracted sentiment features."""
    path = Path(path)
    frame = pd.read_csv(path)
    required = {"date", "central_bank"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{path} must include date and central_bank")
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    frame["central_bank"] = frame["central_bank"].astype(str)
    if frame.duplicated(["date", "central_bank"]).any():
        raise ValueError("communication features must have one row per date and central_bank")
    features = [
        col for col in frame.columns
        if col.startswith(("stmt_", "speech_")) or col in COMMUNICATION_COLUMNS
    ]
    if not features:
        raise ValueError("communication features need stmt_*, speech_*, or has_speeches columns")
    frame[features] = frame[features].apply(pd.to_numeric, errors="coerce")
    frame[features] = frame[features].replace([np.inf, -np.inf], np.nan)
    return frame[["date", "central_bank", *features]], features


def add_communication_features(decisions, communications):
    """Left join Stage 2 sentiment by decision key and impute structural absence as zero."""
    overlap = [col for col in communications.columns if col in decisions.columns and col not in {"date", "central_bank"}]
    base = decisions.drop(columns=overlap)
    merged = base.merge(
        communications, on=["date", "central_bank"], how="left", validate="one_to_one"
    )
    # No aligned extracted document means no observed stance in that document window.
    feature_cols = [c for c in communications.columns if c not in {"date", "central_bank"}]
    merged[feature_cols] = merged[feature_cols].fillna(0.0)
    return merged


def feature_configurations(frame, sentiment_frame=None, sentiment_features=None):
    """Build the seven macro configurations and optional sentiment augmentation."""
    missing_prev = [c for c in PREVIOUS_DECISION_FEATURES if c not in frame.columns]
    if missing_prev:
        raise ValueError(f"Missing previous-decision features: {missing_prev}")
    factor_columns = {factor: factor_features(frame, factor) for factor in FACTOR_NAMES}
    configurations = {}
    for factor, columns in factor_columns.items():
        configurations[f"standalone_{factor}"] = [*PREVIOUS_DECISION_FEATURES, *columns]
    all_macro = [col for factor in FACTOR_NAMES for col in factor_columns[factor]]
    configurations["all_factors"] = [*PREVIOUS_DECISION_FEATURES, *all_macro]
    if sentiment_frame is not None:
        sentiment_features = sentiment_features or [
            col for col in sentiment_frame.columns if col not in {"date", "central_bank"}
        ]
        with_sentiment = add_communication_features(frame, sentiment_frame)
        configurations["all_factors_plus_sentiment"] = [
            *PREVIOUS_DECISION_FEATURES, *all_macro, *sentiment_features
        ]
        return with_sentiment, configurations
    return frame, configurations
