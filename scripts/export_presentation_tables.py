"""Export separated BoC and Fed CSV summary tables for presentation slides and charts."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.models.evaluation import _score  # noqa: E402

DATA_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "results" / "classifier"
OUT_DIR = ROOT_DIR / "results" / "presentation" / "tables"

BANKS = ("BoC", "Fed")
CLASSIFIER_ORDER = ("lightgbm", "logistic", "xgboost", "ordinal_probit")
CONFIG_LABELS = {
    "standalone_unemployment": "Unemployment",
    "standalone_bond_yield": "Bond Yield",
    "standalone_inflation": "Inflation",
    "standalone_housing": "Housing",
    "standalone_stock_market": "Stock Market",
    "standalone_gdp": "GDP",
    "all_factors": "All 6 Macro Factors",
    "all_factors_plus_sentiment": "All 6 Factors + Comms",
}
CONFIG_FEATURE_COUNTS = {
    **{k: 8 for k in CONFIG_LABELS if k.startswith("standalone_")},
    "all_factors": 38,
    "all_factors_plus_sentiment": 49,
}
YEARLY_REGIME_LABELS = {
    ("BoC", 2020): "COVID Emergency Cuts",
    ("BoC", 2021): "Near-Zero Hold",
    ("BoC", 2022): "Rapid Tightening",
    ("BoC", 2023): "Pause-and-Resume Pivot",
    ("BoC", 2024): "Easing Pivot & Cuts",
    ("BoC", 2025): "Easing-to-Hold Transition",
    ("BoC", 2026): "Hold-to-Hike Turn",
    ("Fed", 2020): "COVID Emergency Cuts",
    ("Fed", 2021): "Near-Zero Hold",
    ("Fed", 2022): "Rapid Tightening",
    ("Fed", 2023): "Tightening-to-Pause Pivot",
    ("Fed", 2024): "Late-Year Easing Pivot",
    ("Fed", 2025): "Resumed Easing & Pause",
    ("Fed", 2026): "Hold-to-Hike Turn",
}


def _score_frame(frame: pd.DataFrame) -> dict[str, float]:
    """Reuse Stage 3 scoring logic cleanly without duplicating metric code."""
    return _score(frame)


def _historical_prior_predictions(composite: pd.DataFrame, bank: str) -> pd.DataFrame:
    """Compute expanding historical class-frequency probabilities for one central bank."""
    sub = composite[composite["central_bank"] == bank].copy()
    sub["date"] = pd.to_datetime(sub["date"])
    sub = sub.sort_values("date").reset_index(drop=True)

    rows = []
    for idx, row in sub.iterrows():
        if row["date"].year < 2020:
            continue
        hist = sub.iloc[:idx]["target_id"].to_numpy(dtype=int)
        counts = np.bincount(hist, minlength=3)
        probs = counts / counts.sum()
        rows.append({
            "central_bank": bank,
            "date": row["date"],
            "target_id": int(row["target_id"]),
            "predicted_class": int(probs.argmax()),
            "p_decrease": float(probs[0]),
            "p_maintain": float(probs[1]),
            "p_increase": float(probs[2]),
        })
    return pd.DataFrame(rows)


def _always_maintain_predictions(prior_df: pd.DataFrame) -> pd.DataFrame:
    """Construct degenerate majority-class baseline on the same test window."""
    out = prior_df.copy()
    out["predicted_class"] = 1
    out["p_decrease"] = 0.0
    out["p_maintain"] = 1.0
    out["p_increase"] = 0.0
    return out


def _per_meeting_probs(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Extract normalized true-class probability vectors aligned by meeting date."""
    df = df.sort_values("date").reset_index(drop=True)
    y = df["target_id"].to_numpy(dtype=int)
    probs = np.clip(df[["p_decrease", "p_maintain", "p_increase"]].to_numpy(dtype=float), 1e-12, 1.0)
    probs /= probs.sum(axis=1, keepdims=True)
    return y, probs


def build_dataset_summary(
    composite: pd.DataFrame, comm: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Summarize BoC and Fed datasets separately, including baselines and regime eras."""
    comp = composite.copy()
    comp["date_dt"] = pd.to_datetime(comp["date"])
    comp["year"] = comp["date_dt"].dt.year

    summary_rows = []
    priors: dict[str, dict[str, float]] = {}
    for bank in BANKS:
        sub = comp[comp["central_bank"] == bank].sort_values("date_dt")
        sub_comm = comm[comm["central_bank"] == bank]
        train = sub[sub["year"] < 2020]
        test = sub[sub["year"] >= 2020]
        era_01_08 = sub[sub["year"] <= 2008]
        era_09_19 = sub[(sub["year"] >= 2009) & (sub["year"] <= 2019)]

        prior_df = _historical_prior_predictions(comp, bank)
        prior_scores = _score_frame(prior_df)
        maint_scores = _score_frame(_always_maintain_predictions(prior_df))
        priors[bank] = prior_scores

        bps_vals = sorted(float(v) for v in sub["rate_change_bps"].round(2).unique())
        zero_bps_pct = float((sub["rate_change_bps"].abs() < 1e-6).mean())

        summary_rows.append({
            "central_bank": bank,
            "total_decisions": int(len(sub)),
            "date_start": sub["date"].iloc[0],
            "date_end": sub["date"].iloc[-1],
            "train_decisions_2001_2019": int(len(train)),
            "test_decisions_2020_2026": int(len(test)),
            "decrease_count": int((sub["target_id"] == 0).sum()),
            "maintain_count": int((sub["target_id"] == 1).sum()),
            "increase_count": int((sub["target_id"] == 2).sum()),
            "maintain_pct": round(float((sub["target_id"] == 1).mean()), 4),
            "pct_zero_bps_moves": round(zero_bps_pct, 4),
            "observed_bps_steps": "|".join(f"{v:g}" for v in bps_vals),
            "era_2001_2008_n": int(len(era_01_08)),
            "era_2001_2008_hold_pct": round(float((era_01_08["target_id"] == 1).mean()), 4),
            "era_2009_2019_n": int(len(era_09_19)),
            "era_2009_2019_hold_pct": round(float((era_09_19["target_id"] == 1).mean()), 4),
            "era_2009_2019_rate_mean": round(float(era_09_19["policy_rate"].mean()), 2),
            "era_2009_2019_infl_mean": round(float(era_09_19["inflation"].mean()), 2),
            "era_2020_2026_hold_pct": round(float((test["target_id"] == 1).mean()), 4),
            "era_2020_2026_rate_mean": round(float(test["policy_rate"].mean()), 2),
            "era_2020_2026_infl_mean": round(float(test["inflation"].mean()), 2),
            "era_2020_2026_infl_max": round(float(test["inflation"].max()), 2),
            "total_statements": int(sub_comm["statement_count"].sum()),
            "total_speeches": int(sub_comm["speech_count"].sum()),
            "mean_speeches_per_meeting": round(float(sub_comm["speech_count"].mean()), 2),
            "median_speeches_per_meeting": round(float(sub_comm["speech_count"].median()), 1),
            "max_speeches_per_meeting": int(sub_comm["speech_count"].max()),
            "zero_speech_meetings": int((sub_comm["has_speeches"] == 0).sum()),
            "baseline_always_maintain_acc": round(float(maint_scores["accuracy"]), 4),
            "baseline_always_maintain_macro_f1": round(float(maint_scores["macro_f1"]), 4),
            "baseline_prior_brier": round(float(prior_scores["brier"]), 4),
            "baseline_prior_log_loss": round(float(prior_scores["log_loss"]), 4),
            "baseline_prior_acc": round(float(prior_scores["accuracy"]), 4),
            "baseline_prior_macro_f1": round(float(prior_scores["macro_f1"]), 4),
            "baseline_prior_qwk": round(float(prior_scores["qwk"]), 4),
        })
    return pd.DataFrame(summary_rows), priors


def build_part2_model_tradeoffs(
    oof: pd.DataFrame, priors: dict[str, dict[str, float]]
) -> pd.DataFrame:
    """Summarize all 4 classifier families separately by bank for Part 2 (Model Presentation)."""
    rows = []
    configs = ("all_factors", "all_factors_plus_sentiment", "standalone_bond_yield", "standalone_inflation")
    for bank in BANKS:
        prior = priors[bank]
        for cfg in configs:
            for clf in CLASSIFIER_ORDER:
                sub = oof[
                    (oof["central_bank"] == bank)
                    & (oof["feature_configuration"] == cfg)
                    & (oof["classifier"] == clf)
                ]
                scores = _score_frame(sub)
                rows.append({
                    "central_bank": bank,
                    "feature_configuration": cfg,
                    "config_label": CONFIG_LABELS[cfg],
                    "classifier": clf,
                    "feature_count": CONFIG_FEATURE_COUNTS[cfg],
                    "n_test": int(scores["n"]),
                    "brier": round(float(scores["brier"]), 4),
                    "log_loss": round(float(scores["log_loss"]), 4),
                    "macro_f1": round(float(scores["macro_f1"]), 4),
                    "qwk": round(float(scores["qwk"]), 4),
                    "accuracy": round(float(scores["accuracy"]), 4),
                    "delta_brier_vs_prior": round(float(scores["brier"] - prior["brier"]), 4),
                    "delta_log_loss_vs_prior": round(float(scores["log_loss"] - prior["log_loss"]), 4),
                    "mean_p_maintain": round(float(sub["p_maintain"].mean()), 4),
                    "std_p_maintain": round(float(sub["p_maintain"].std()), 4),
                })
    return pd.DataFrame(rows)


def build_rq1_table(oof: pd.DataFrame, priors: dict[str, dict[str, float]]) -> pd.DataFrame:
    """Compare the 6 standalone macro factors vs all_factors per bank (RQ1a & RQ1b)."""
    rq1_configs = [c for c in CONFIG_LABELS if c != "all_factors_plus_sentiment"]
    raw_rows = []
    for bank in BANKS:
        prior = priors[bank]
        for clf in CLASSIFIER_ORDER:
            for cfg in rq1_configs:
                sub = oof[
                    (oof["central_bank"] == bank)
                    & (oof["feature_configuration"] == cfg)
                    & (oof["classifier"] == clf)
                ]
                scores = _score_frame(sub)
                raw_rows.append({
                    "central_bank": bank,
                    "classifier": clf,
                    "feature_configuration": cfg,
                    "factor_label": CONFIG_LABELS[cfg],
                    "feature_count": CONFIG_FEATURE_COUNTS[cfg],
                    "n_test": int(scores["n"]),
                    "brier": round(float(scores["brier"]), 4),
                    "log_loss": round(float(scores["log_loss"]), 4),
                    "macro_f1": round(float(scores["macro_f1"]), 4),
                    "qwk": round(float(scores["qwk"]), 4),
                    "accuracy": round(float(scores["accuracy"]), 4),
                    "delta_brier_vs_prior": round(float(scores["brier"] - prior["brier"]), 4),
                    "delta_log_loss_vs_prior": round(float(scores["log_loss"] - prior["log_loss"]), 4),
                    "delta_macro_f1_vs_prior": round(float(scores["macro_f1"] - prior["macro_f1"]), 4),
                })
    df = pd.DataFrame(raw_rows)
    standalone_mask = df["feature_configuration"].str.startswith("standalone_")
    df["standalone_rank_by_brier"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    df.loc[standalone_mask, "standalone_rank_by_brier"] = (
        df[standalone_mask]
        .groupby(["central_bank", "classifier"])["brier"]
        .rank(method="min", ascending=True)
        .astype("Int64")
    )
    df["standalone_rank_by_macro_f1"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    df.loc[standalone_mask, "standalone_rank_by_macro_f1"] = (
        df[standalone_mask]
        .groupby(["central_bank", "classifier"])["macro_f1"]
        .rank(method="min", ascending=False)
        .astype("Int64")
    )
    clf_rank = {name: i for i, name in enumerate(CLASSIFIER_ORDER)}
    df["_clf_ord"] = df["classifier"].map(clf_rank)
    df = df.sort_values(
        ["central_bank", "_clf_ord", "brier", "macro_f1"],
        ascending=[True, True, True, False],
    ).drop(columns="_clf_ord")
    return df.reset_index(drop=True)


def build_rq2_table(oof: pd.DataFrame) -> pd.DataFrame:
    """Compare all_factors vs all_factors_plus_sentiment on paired decisions per bank (RQ2)."""
    rows = []
    for bank in BANKS:
        for clf in CLASSIFIER_ORDER:
            macro_df = oof[
                (oof["central_bank"] == bank)
                & (oof["classifier"] == clf)
                & (oof["feature_configuration"] == "all_factors")
            ].sort_values("date").reset_index(drop=True)
            comms_df = oof[
                (oof["central_bank"] == bank)
                & (oof["classifier"] == clf)
                & (oof["feature_configuration"] == "all_factors_plus_sentiment")
            ].sort_values("date").reset_index(drop=True)

            if not (macro_df["date"] == comms_df["date"]).all():
                raise ValueError(f"Date alignment mismatch in RQ2 comparison for {bank} / {clf}")

            s_macro = _score_frame(macro_df)
            s_comms = _score_frame(comms_df)

            y, p_macro = _per_meeting_probs(macro_df)
            _, p_comms = _per_meeting_probs(comms_df)
            one_hot = np.eye(3)[y]
            ll_macro = -np.log(p_macro[np.arange(len(y)), y])
            ll_comms = -np.log(p_comms[np.arange(len(y)), y])
            br_macro = np.sum((p_macro - one_hot) ** 2, axis=1)
            br_comms = np.sum((p_comms - one_hot) ** 2, axis=1)

            hit_macro = macro_df["predicted_class"].to_numpy(int) == y
            hit_comms = comms_df["predicted_class"].to_numpy(int) == y
            n = len(y)

            rows.append({
                "central_bank": bank,
                "classifier": clf,
                "n_test": n,
                "brier_macro_only": round(float(s_macro["brier"]), 4),
                "brier_plus_comms": round(float(s_comms["brier"]), 4),
                "delta_brier": round(float(s_comms["brier"] - s_macro["brier"]), 4),
                "log_loss_macro_only": round(float(s_macro["log_loss"]), 4),
                "log_loss_plus_comms": round(float(s_comms["log_loss"]), 4),
                "delta_log_loss": round(float(s_comms["log_loss"] - s_macro["log_loss"]), 4),
                "macro_f1_macro_only": round(float(s_macro["macro_f1"]), 4),
                "macro_f1_plus_comms": round(float(s_comms["macro_f1"]), 4),
                "delta_macro_f1": round(float(s_comms["macro_f1"] - s_macro["macro_f1"]), 4),
                "qwk_macro_only": round(float(s_macro["qwk"]), 4),
                "qwk_plus_comms": round(float(s_comms["qwk"]), 4),
                "delta_qwk": round(float(s_comms["qwk"] - s_macro["qwk"]), 4),
                "accuracy_macro_only": round(float(s_macro["accuracy"]), 4),
                "accuracy_plus_comms": round(float(s_comms["accuracy"]), 4),
                "delta_accuracy": round(float(s_comms["accuracy"] - s_macro["accuracy"]), 4),
                "meetings_brier_improved": int((br_comms < br_macro).sum()),
                "pct_brier_improved": round(float((br_comms < br_macro).mean()), 4),
                "meetings_log_loss_improved": int((ll_comms < ll_macro).sum()),
                "pct_log_loss_improved": round(float((ll_comms < ll_macro).mean()), 4),
                "acc_flipped_correct": int((~hit_macro & hit_comms).sum()),
                "acc_flipped_wrong": int((hit_macro & ~hit_comms).sum()),
            })
    return pd.DataFrame(rows)


def build_yearly_regimes(oof: pd.DataFrame, yearly: pd.DataFrame) -> pd.DataFrame:
    """Summarize 2020-2026 annual cycle regimes and LightGBM scores per central bank."""
    ref_oof = oof[
        (oof["feature_configuration"] == "all_factors") & (oof["classifier"] == "lightgbm")
    ]
    rows = []
    for bank in BANKS:
        for year in sorted(ref_oof[ref_oof["central_bank"] == bank]["test_year"].unique()):
            yr_decisions = ref_oof[(ref_oof["central_bank"] == bank) & (ref_oof["test_year"] == year)]
            counts = yr_decisions["target_id"].value_counts().to_dict()

            ym_macro = yearly[
                (yearly["central_bank"] == bank)
                & (yearly["test_year"] == year)
                & (yearly["classifier"] == "lightgbm")
                & (yearly["feature_configuration"] == "all_factors")
            ].iloc[0]
            ym_comms = yearly[
                (yearly["central_bank"] == bank)
                & (yearly["test_year"] == year)
                & (yearly["classifier"] == "lightgbm")
                & (yearly["feature_configuration"] == "all_factors_plus_sentiment")
            ].iloc[0]

            rows.append({
                "central_bank": bank,
                "test_year": int(year),
                "cycle_regime": YEARLY_REGIME_LABELS[(bank, int(year))],
                "n_decisions": int(len(yr_decisions)),
                "n_decrease": int(counts.get(0, 0)),
                "n_maintain": int(counts.get(1, 0)),
                "n_increase": int(counts.get(2, 0)),
                "lgbm_brier_macro_only": round(float(ym_macro["brier"]), 4),
                "lgbm_brier_plus_comms": round(float(ym_comms["brier"]), 4),
                "lgbm_log_loss_macro_only": round(float(ym_macro["log_loss"]), 4),
                "lgbm_log_loss_plus_comms": round(float(ym_comms["log_loss"]), 4),
                "lgbm_accuracy_macro_only": round(float(ym_macro["accuracy"]), 4),
                "lgbm_accuracy_plus_comms": round(float(ym_comms["accuracy"]), 4),
            })
    return pd.DataFrame(rows)


def build_confusion_matrices(oof: pd.DataFrame) -> pd.DataFrame:
    """Export separated BoC and Fed 3x3 confusion matrices for LightGBM models."""
    class_names = {0: "decrease", 1: "maintain", 2: "increase"}
    rows = []
    for bank in BANKS:
        for cfg in ("all_factors", "all_factors_plus_sentiment"):
            sub = oof[
                (oof["central_bank"] == bank)
                & (oof["feature_configuration"] == cfg)
                & (oof["classifier"] == "lightgbm")
            ]
            cm = confusion_matrix(sub["target_id"], sub["predicted_class"], labels=[0, 1, 2])
            total = int(cm.sum())
            opposite_errors = int(cm[0, 2] + cm[2, 0])
            adjacent_errors = int(cm[0, 1] + cm[1, 0] + cm[1, 2] + cm[2, 1])
            for actual_idx in range(3):
                row_sum = int(cm[actual_idx].sum())
                for pred_idx in range(3):
                    count = int(cm[actual_idx, pred_idx])
                    rows.append({
                        "central_bank": bank,
                        "feature_configuration": cfg,
                        "config_label": CONFIG_LABELS[cfg],
                        "actual_class": class_names[actual_idx],
                        "predicted_class": class_names[pred_idx],
                        "count": count,
                        "row_pct": round(count / row_sum, 4) if row_sum else 0.0,
                        "bank_total_decisions": total,
                        "opposite_direction_errors_total": opposite_errors,
                        "adjacent_errors_total": adjacent_errors,
                    })
    return pd.DataFrame(rows)


def main() -> None:
    composite = pd.read_csv(DATA_DIR / "composite_dataset.csv")
    comm = pd.read_csv(DATA_DIR / "communication_features.csv")
    oof = pd.read_csv(RESULTS_DIR / "out_of_fold_predictions.csv")
    yearly = pd.read_csv(RESULTS_DIR / "yearly_model_metrics.csv")

    if sorted(oof["test_year"].unique().tolist()) != [2020, 2021, 2022, 2023, 2024, 2025, 2026]:
        raise ValueError("Expected 2020-2026 test window in out_of_fold_predictions.csv")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_df, priors = build_dataset_summary(composite, comm)
    part2_df = build_part2_model_tradeoffs(oof, priors)
    rq1_df = build_rq1_table(oof, priors)
    rq2_df = build_rq2_table(oof)
    yearly_df = build_yearly_regimes(oof, yearly)
    cm_df = build_confusion_matrices(oof)

    outputs = {
        "01_dataset_summary_by_bank.csv": summary_df,
        "02_part2_classifier_tradeoffs_by_bank.csv": part2_df,
        "03_rq1_standalone_vs_all_factors_by_bank.csv": rq1_df,
        "04_rq2_communications_impact_by_bank.csv": rq2_df,
        "05_yearly_cycles_2020_2026_by_bank.csv": yearly_df,
        "06_confusion_matrices_lightgbm_by_bank.csv": cm_df,
    }
    for filename, frame in outputs.items():
        non_rank_cols = [c for c in frame.columns if not c.startswith("standalone_rank_")]
        if frame[non_rank_cols].isna().any().any():
            raise ValueError(f"Unexpected NaN values in generated table: {filename}")
        if "standalone_rank_by_brier" in frame.columns:
            standalone_rows = frame["feature_configuration"].str.startswith("standalone_")
            if frame.loc[standalone_rows, ["standalone_rank_by_brier", "standalone_rank_by_macro_f1"]].isna().any().any():
                raise ValueError(f"Missing standalone ranks in {filename}")
        frame.to_csv(OUT_DIR / filename, index=False)
        print(f"Wrote {filename} ({len(frame)} rows, {len(frame.columns)} cols)")


if __name__ == "__main__":
    main()
