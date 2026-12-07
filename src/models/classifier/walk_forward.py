"""Per-decision expanding-window out-of-fold predictions."""
import json

import numpy as np
import pandas as pd

from .estimators import fit_predict_proba


def _feature_matrix(frame, features):
    matrix = frame.loc[:, features].apply(pd.to_numeric, errors="coerce")
    return matrix.replace([np.inf, -np.inf], np.nan).astype(float)


def predict_walk_forward(frame, feature_names, model_name, classifier_name,
                         start_test_year=2023, random_state=419):
    """Refit before each test decision using only earlier outcomes for that bank."""
    frame = frame.sort_values("date").reset_index(drop=True)
    x = _feature_matrix(frame, feature_names)
    y = frame.target_id.astype(int).to_numpy()
    dates = frame.date
    predictions = []
    # Each row is predicted from strictly earlier decision dates. Test-period
    # outcomes enter later fits only after their own decision date has passed.
    for row_index, decision_date in enumerate(dates):
        if decision_date.year < start_test_year:
            continue
        train_mask = (dates < decision_date).to_numpy()
        y_train = y[train_mask]
        if len(y_train) == 0 or np.unique(y_train).size < 2:
            continue
        collect_importance = model_name == "all_factors"
        fitted = fit_predict_proba(
            classifier_name,
            x.loc[train_mask], y_train,
            x.loc[[row_index]], random_state=random_state,
            return_importance=collect_importance,
        )
        if collect_importance:
            probabilities, importance_method, importance = fitted
        else:
            probabilities, importance_method, importance = fitted, "not_collected", {}
        probabilities = probabilities[0]
        training_frame = frame.loc[train_mask]
        row = frame.iloc[row_index]
        predictions.append({
            "model": model_name,
            "classifier": classifier_name,
            "feature_configuration": model_name,
            "test_year": int(decision_date.year),
            "date": decision_date,
            "central_bank": row.central_bank,
            "target_id": int(y[row_index]),
            "predicted_class": int(probabilities.argmax()),
            "p_decrease": float(probabilities[0]),
            "p_maintain": float(probabilities[1]),
            "p_increase": float(probabilities[2]),
            "training_rows": int(train_mask.sum()),
            "training_through_date": training_frame.date.max().date().isoformat(),
            "feature_importance_method": importance_method,
            "feature_importance": json.dumps(importance, sort_keys=True),
        })
    return pd.DataFrame(predictions)
