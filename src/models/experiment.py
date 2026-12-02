"""Full-feature model comparison, native importance analysis, and compact exports."""
import json
from pathlib import Path
import pandas as pd
from .data import (
    join_communication_features,
    load_communication_features,
    load_decisions,
    numeric_features,
)
from .classifier.estimators import CLASSIFIER_NAMES
from .classifier.walk_forward import predict_walk_forward
from .evaluation import summarize_predictions, summarize_folds


def _aggregate_importance(predictions):
    rows = []
    for row in predictions.itertuples(index=False):
        importance_map = json.loads(row.feature_importance)
        for feature, value in importance_map.items():
            rows.append({
                "model": row.model,
                "model_family": row.model_family,
                "central_bank": row.central_bank,
                "fold_start_year": row.fold_start_year,
                "feature": feature,
                "importance_method": row.feature_importance_method,
                "importance": value,
            })
    detail = pd.DataFrame(rows)
    return detail.groupby(
        ["model", "model_family", "central_bank", "fold_start_year", "feature", "importance_method"],
        as_index=False,
    ).agg(mean_importance=("importance", "mean"), std_importance=("importance", "std"),
          decisions=("importance", "size"))


def run_experiment(data_dir, communication_path, output_dir, test_years=1,
                   random_state=419, classifier_names=CLASSIFIER_NAMES,
                   tuning_metric="macro_f1", test_start_year=2023):
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    decisions = load_decisions(data_dir)
    prediction_frames = []

    def run_set(name, frame, features):
        for family in classifier_names:
            prediction_frames.append(predict_walk_forward(
                model_name=name,
                classifier_name=family,
                frame=frame,
                feature_names=features,
                test_years=test_years,
                random_state=random_state,
                tuning_metric=tuning_metric,
                start_test_year=test_start_year,
            ))

    # Fit one independent composite model per central bank; no pooled model is trained.
    composite_features = numeric_features(decisions)
    banks = sorted(decisions.central_bank.unique())
    for bank in banks:
        bank_frame = decisions.loc[decisions.central_bank == bank].copy()
        run_set(f"{bank}__composite_full", bank_frame, composite_features)

    if communication_path is not None:
        communications, communication_features = load_communication_features(communication_path)
        joined = join_communication_features(decisions, communications, communication_features)
        for bank in banks:
            bank_frame = joined.loc[joined.central_bank == bank].copy()
            comm_features = list(communication_features)
            if "communication_data_missing" in bank_frame:
                comm_features.append("communication_data_missing")
            run_set(f"{bank}__communications_only", bank_frame, comm_features)
            run_set(f"{bank}__composite_plus_nlp_full", bank_frame,
                    list(dict.fromkeys(composite_features + comm_features)))

    all_predictions = pd.concat(prediction_frames, ignore_index=True)
    metrics = summarize_predictions(all_predictions)
    metrics = metrics.merge(
        all_predictions[["model", "model_family"]].drop_duplicates(),
        on="model", how="left", validate="many_to_one")
    summary = summarize_folds(metrics)
    importance = _aggregate_importance(all_predictions)
    parameters = all_predictions[[
        "model", "model_family", "central_bank", "fold_start_year", "best_params", "tuning_metric",
        "tuning_score", "tuned_on_validation_year"
    ]].drop_duplicates()

    fold_validation = all_predictions[[
        "model", "model_family", "central_bank", "fold_start_year", "tuning_score"
    ]].drop_duplicates()
    validation_scores = fold_validation.groupby(["central_bank", "model"], as_index=False).agg(
        model_family=("model_family", "first"), tuning_score=("tuning_score", "mean"))
    validation_scores = validation_scores.dropna(subset=["tuning_score"])
    if validation_scores.empty:
        raise RuntimeError("No model produced a valid inner-validation score")
    selected_rows = []
    for bank, bank_scores in validation_scores.groupby("central_bank"):
        selected = bank_scores.sort_values(
            "tuning_score", ascending=(tuning_metric == "log_loss")).iloc[0]
        selected_rows.append({
            "central_bank": bank,
            "selected_model": str(selected.model),
            "selection_metric": tuning_metric,
            "mean_validation_score": float(selected.tuning_score),
            "selection_basis": "mean inner-validation score for this bank; outer test metrics were not used",
        })
    selected_record = pd.DataFrame(selected_rows)
    selected_models = set(selected_record.selected_model)
    best_predictions = all_predictions.loc[all_predictions.model.isin(selected_models)].copy()

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "yearly_model_metrics.csv", index=False)
    parameters.to_csv(output_dir / "best_parameters.csv", index=False)
    selected_record.to_csv(output_dir / "selected_model.csv", index=False)
    best_predictions.drop(columns=["feature_importance"]).to_csv(
        output_dir / "best_model_predictions.csv", index=False)

    # Clean outputs from the previous feature-ablation/all-model-prediction layout.
    obsolete = [
        output_dir / "feature_ablation_importance.csv",
        output_dir / "feature_importance.csv",
        output_dir / "metrics_by_fold.csv",
        output_dir / "summary_metrics.csv",
        output_dir / "walk_forward_predictions.csv",
    ]
    generated_names = {"predictions.csv", "metrics_by_fold.csv", "summary_metrics.csv", "best_parameters.csv"}
    known_families = {"logistic", "lightgbm", "xgboost", "ordinal_probit"}
    for model_dir in output_dir.iterdir():
        if model_dir.is_dir() and any(model_dir.name.endswith("__" + family) for family in known_families):
            obsolete.extend(model_dir / name for name in generated_names)
    for path in obsolete:
        if path.is_file():
            path.unlink()
    for model_dir in output_dir.iterdir():
        if model_dir.is_dir() and any(model_dir.name.endswith("__" + family) for family in known_families) and not any(model_dir.iterdir()):
            model_dir.rmdir()
    return best_predictions, metrics, summary, selected_record, importance
