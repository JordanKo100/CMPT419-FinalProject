"""Expanding-window out-of-fold predictions for one classifier family."""
import json
import numpy as np
import pandas as pd
from .estimators import fit_predict_proba, parameter_candidates, tune_classifier


def expanding_splits(dates, test_years=1, start_test_year=2023):
    first = max(dates.min().year + 1, start_test_year)
    last = dates.max().year
    for year in range(first, last + 1, test_years):
        train = dates < pd.Timestamp(year=year, month=1, day=1)
        test = (dates.dt.year >= year) & (dates.dt.year < year + test_years)
        if train.any() and test.any():
            yield train.to_numpy(), test.to_numpy(), year


def _feature_matrix(frame, features):
    x = frame[features].astype(float).replace([np.inf, -np.inf], np.nan)
    if frame["central_bank"].nunique() > 1:
        banks = pd.get_dummies(frame.central_bank.astype(str), prefix="bank", dtype=float)
        for col in ("bank_BoC", "bank_Fed"):
            if col not in banks:
                banks[col] = 0.0
        x = pd.concat([x.reset_index(drop=True), banks[["bank_BoC", "bank_Fed"]].reset_index(drop=True)], axis=1)
    return x


def predict_walk_forward(model_name, classifier_name, frame, feature_names,
                         test_years=1, random_state=419, tuning_metric="macro_f1", start_test_year=2023):
    """Tune before each test block, then refit before every decision using all prior outcomes."""
    frame = frame.sort_values(["date", "central_bank"]).reset_index(drop=True)
    y = frame.target_id.astype(int).to_numpy()
    x = _feature_matrix(frame, feature_names)
    predictions = []
    dates = frame["date"]

    for _initial_train, test, fold_year in expanding_splits(dates, test_years, start_test_year):
        # Select settings using only data available before this calendar test block.
        year_train = (dates < pd.Timestamp(year=fold_year, month=1, day=1)).to_numpy()
        if len(np.unique(y[year_train])) < 2:
            continue
        latest_train_year = int(dates.loc[year_train].dt.year.max())
        year_values = dates.dt.year.to_numpy()
        inner_train = year_train & (year_values < latest_train_year)
        inner_valid = year_train & (year_values == latest_train_year)
        candidates = parameter_candidates(classifier_name)
        best_params = candidates[len(candidates) // 2]
        tuning_score, tuned_on_year = None, None
        if inner_train.sum() > 0 and inner_valid.sum() > 0 and len(np.unique(y[inner_train])) >= 2:
            try:
                best_params, tuning_score = tune_classifier(
                    classifier_name, x.loc[inner_train], y[inner_train],
                    x.loc[inner_valid], y[inner_valid], tuning_metric, random_state)
                tuned_on_year = latest_train_year
            except RuntimeError:
                # Retain a deterministic default if the validation fit is degenerate.
                pass

        # Predict decisions one at a time. Outcomes from earlier decisions in this
        # test block are available before a later decision and join its training set.
        for row_index in np.flatnonzero(test):
            decision_date = dates.iloc[row_index]
            decision_train = (dates < decision_date).to_numpy()
            if len(np.unique(y[decision_train])) < 2:
                continue
            probabilities, importance_method, importance = fit_predict_proba(
                classifier_name, x.loc[decision_train], y[decision_train],
                x.loc[[row_index]], best_params, random_state, return_importance=True)
            probabilities = probabilities[0]
            row = frame.iloc[row_index]
            predictions.append({
                "model": f"{model_name}__{classifier_name}",
                "model_family": classifier_name,
                "fold_start_year": fold_year,
                "best_params": __import__("json").dumps(best_params, sort_keys=True),
                "tuning_metric": tuning_metric,
                "tuning_score": tuning_score,
                "tuned_on_validation_year": tuned_on_year,
                "training_rows": int(decision_train.sum()),
                "training_through_date": dates.loc[decision_train].max().date().isoformat(),
                "date": decision_date,
                "central_bank": row.central_bank,
                "target_id": int(y[row_index]),
                "feature_importance_method": importance_method,
                "feature_importance": json.dumps(importance, sort_keys=True),
                "predicted_class": int(probabilities.argmax()),
                "p_decrease": float(probabilities[0]),
                "p_maintain": float(probabilities[1]),
                "p_increase": float(probabilities[2]),
            })
    return pd.DataFrame(predictions)
