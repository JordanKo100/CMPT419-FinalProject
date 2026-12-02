"""Load macro decision data and aligned communication stance features."""
from pathlib import Path
import numpy as np
import pandas as pd

FACTOR_NAMES = ("inflation", "unemployment", "gdp", "housing", "stock_market", "bond_yield")
LABELS = {"decrease": 0, "maintain": 1, "increase": 2}
EXCLUDE_TARGETS = {"policy_rate", "rate_change_bps", "target_id"}
COMMUNICATION_COUNTS = ("statement_count", "speech_count", "comms_count")
COMMUNICATION_FLAGS = ("has_speeches",)
COMMUNICATION_MISSING_FLAG = "communication_data_missing"


def load_decisions(data_dir):
    frame = pd.read_csv(Path(data_dir) / "composite_dataset.csv")
    frame["date"] = pd.to_datetime(frame.date)
    frame["target_id"] = frame.target.map(LABELS).fillna(frame.target_id).astype(int)
    frame["central_bank"] = frame.central_bank.astype(str)
    if not set(frame.target_id.unique()).issubset({0, 1, 2}):
        raise ValueError("target_id must encode decrease/maintain/increase as 0/1/2")
    return frame


def load_communication_features(path):
    """Load numeric communication aggregates, retaining missing values for fold imputation."""
    if path is None or not Path(path).exists():
        raise FileNotFoundError("Communication feature CSV is required; set COMMUNICATION_DATA in the notebook")
    stance = pd.read_csv(path)
    if not {"date", "central_bank"}.issubset(stance.columns):
        raise ValueError("Communication feature CSV must include date and central_bank")
    stance["date"] = pd.to_datetime(stance.date)
    stance["central_bank"] = stance.central_bank.astype(str)
    stance_features = [c for c in stance if c.startswith(("stmt_", "speech_"))]
    if not stance_features:
        raise ValueError("Communication feature CSV needs numeric stmt_* and/or speech_* columns")
    if stance.duplicated(["date", "central_bank"]).any():
        raise ValueError("Communication feature CSV must have one row per date and central_bank")
    features = [c for c in (*COMMUNICATION_COUNTS, *COMMUNICATION_FLAGS) if c in stance.columns]
    features += stance_features
    features = list(dict.fromkeys(features))
    stance[features] = stance[features].apply(pd.to_numeric, errors="coerce")
    stance[features] = stance[features].replace([np.inf, -np.inf], np.nan)
    return stance[["date", "central_bank", *features]], features


def numeric_features(frame, prefixes=None, exclude=EXCLUDE_TARGETS):
    cols = [c for c in frame.select_dtypes(include=[np.number]).columns if c not in exclude]
    if prefixes:
        cols = [c for c in cols if c.startswith(tuple(prefixes))]
    if not cols:
        raise ValueError("No numeric model features found")
    return cols


def join_communication_features(decisions, communications, communication_features):
    """Join communications on decision date/bank and mark rows without a match."""
    # Prefer counts from the communication feature table when the composite
    # dataset already contains the same columns.
    overlaps = [column for column in communication_features if column in decisions.columns]
    base = decisions.drop(columns=overlaps)
    joined = base.merge(
        communications, on=["date", "central_bank"], how="left", validate="one_to_one",
        indicator="_communication_merge",
    )
    missing_row = joined["_communication_merge"].eq("left_only")
    joined[COMMUNICATION_MISSING_FLAG] = missing_row.astype(float)
    joined = joined.drop(columns="_communication_merge")

    # A missing communication row means no extracted documents were available;
    # keep the decision and expose that fact as a model feature.
    if missing_row.any():
        joined.loc[missing_row, communication_features] = joined.loc[
            missing_row, communication_features
        ].fillna(0)

    # Missing speech aggregates are structural when no speeches were observed.
    # Counts/flags let the model distinguish this from a measured zero stance.
    for prefix, count_column in (("stmt_", "statement_count"), ("speech_", "speech_count")):
        if count_column in joined:
            no_documents = joined[count_column].eq(0)
            structural_columns = [c for c in communication_features if c.startswith(prefix)]
            if structural_columns and no_documents.any():
                joined.loc[no_documents, structural_columns] = joined.loc[
                    no_documents, structural_columns
                ].fillna(0)

    if "has_speeches" in joined and "speech_count" in joined:
        joined["has_speeches"] = joined["has_speeches"].fillna(
            joined["speech_count"].gt(0).astype(float)
        )
    return joined
