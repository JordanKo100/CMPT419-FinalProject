"""Classifier backends and compact, chronological hyperparameter searches."""
import numpy as np
import pandas as pd
import warnings
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import cohen_kappa_score, f1_score, log_loss

CLASSIFIER_NAMES = ("logistic", "lightgbm", "xgboost", "ordinal_probit")


def _impute_from_training_fold(x_train, x_test):
    """Median-impute using only the current training fold; preserve columns.

    Entirely empty training columns are retained and filled with zero by
    scikit-learn, so feature names and importance positions stay aligned.
    """
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    train_values = imputer.fit_transform(x_train)
    test_values = imputer.transform(x_test)
    return (
        pd.DataFrame(train_values, columns=x_train.columns, index=x_train.index),
        pd.DataFrame(test_values, columns=x_test.columns, index=x_test.index),
    )


def parameter_candidates(name):
    if name == "logistic":
        return [{"C": c} for c in (0.03, 0.3, 3.0)]
    if name == "lightgbm":
        base = {"min_child_samples": 5, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0}
        return [
            {**base, "n_estimators": 150, "num_leaves": 7,  "max_depth": 3},
            {**base, "n_estimators": 250, "num_leaves": 15, "max_depth": 4},
            {**base, "n_estimators": 350, "num_leaves": 15, "max_depth": 5},
        ]
    if name == "xgboost":
        base = {"min_child_weight": 2, "subsample": 0.8, "colsample_bytree": 0.8}
        return [
            {**base, "n_estimators": 150, "max_depth": 2, "learning_rate": 0.04},
            {**base, "n_estimators": 250, "max_depth": 3, "learning_rate": 0.04},
            {**base, "n_estimators": 300, "max_depth": 4, "learning_rate": 0.025},
        ]
    if name == "ordinal_probit":
        return [{"method": "bfgs", "maxiter": 500}]   # one setting; check convergence instead
    raise ValueError(f"Unknown classifier: {name}")


def _fit_predict_proba(name, x_train, y_train, x_test, params, random_state=419, return_importance=False):
    x_train, x_test = _impute_from_training_fold(x_train, x_test)
    if name == "logistic":
        estimator = make_pipeline(StandardScaler(), LogisticRegression(
            C=params["C"], max_iter=3000, class_weight="balanced", random_state=random_state))
        estimator.fit(x_train, y_train)
        raw, classes = estimator.predict_proba(x_test), estimator[-1].classes_
        importance_values = np.abs(estimator[-1].coef_).mean(axis=0)
        importance_method = "mean_absolute_standardized_coefficient"
    elif name == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:
            raise ImportError("LightGBM model selected; install requirements.txt") from exc
        estimator = LGBMClassifier(objective="multiclass", learning_rate=0.04,
            verbosity=-1, class_weight="balanced", random_state=random_state, n_jobs=-1,
            importance_type="gain", **params)
        estimator.fit(x_train, y_train)
        raw, classes = estimator.predict_proba(x_test), estimator.classes_
        importance_values = estimator.feature_importances_
        importance_method = "gain"
    elif name == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ImportError("XGBoost model selected; install requirements.txt") from exc
        estimator = XGBClassifier(objective="multi:softprob", num_class=3,
            reg_lambda=2.0,
            eval_metric="mlogloss", random_state=random_state, n_jobs=-1,
            importance_type="gain", **params)
        estimator.fit(x_train, y_train)
        raw, classes = estimator.predict_proba(x_test), estimator.classes_
        importance_values = estimator.feature_importances_
        importance_method = "gain"
    elif name == "ordinal_probit":
        try:
            from statsmodels.miscmodels.ordinal_model import OrderedModel
            from statsmodels.tools.sm_exceptions import HessianInversionWarning
        except ImportError as exc:
            raise ImportError("Ordinal probit requires statsmodels; install requirements.txt") from exc
        scaler = StandardScaler().fit(x_train)
        train_scaled, test_scaled = scaler.transform(x_train), scaler.transform(x_test)
        model = OrderedModel(np.asarray(y_train, dtype=int), train_scaled, distr="probit")
        # Covariance inversion is only needed for standard errors, not probabilities.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=HessianInversionWarning)
            fitted = model.fit(method=params["method"], maxiter=params["maxiter"], disp=False)
        if not fitted.mle_retvals.get("converged", True):
            raise RuntimeError("Ordinal probit optimizer did not converge")
        raw = np.asarray(fitted.model.predict(fitted.params, exog=test_scaled))
        if not np.isfinite(raw).all():
            raise RuntimeError("Ordinal probit returned non-finite probabilities")
        classes = np.arange(raw.shape[1])
        importance_values = np.abs(np.asarray(fitted.params[:x_train.shape[1]]))
        importance_method = "absolute_standardized_coefficient"
    else:
        raise ValueError(f"Unknown classifier: {name}")
    probabilities = np.zeros((len(x_test), 3), dtype=float)
    for j, klass in enumerate(classes):
        probabilities[:, int(klass)] = raw[:, j]
    probabilities = np.clip(probabilities, 1e-9, None)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    if not return_importance:
        return probabilities
    importance_values = np.asarray(importance_values, dtype=float)
    importance_values = np.nan_to_num(importance_values, nan=0.0, posinf=0.0, neginf=0.0)
    total = importance_values.sum()
    if total > 0:
        importance_values = importance_values / total
    names = list(x_train.columns)
    importance = dict(zip(names, importance_values.tolist()))
    return probabilities, importance_method, importance


def tune_classifier(name, x_train, y_train, x_valid, y_valid, metric="macro_f1", random_state=419):
    """Select parameters on a validation slice strictly inside the outer training fold."""
    if metric not in {"macro_f1", "qwk", "log_loss"}:
        raise ValueError("Tuning metric must be macro_f1, qwk, or log_loss")
    best_params, best_score = None, None
    for params in parameter_candidates(name):
        try:
            probabilities = _fit_predict_proba(name, x_train, y_train, x_valid, params, random_state)
        except (ValueError, RuntimeError, np.linalg.LinAlgError):
            continue
        if metric == "macro_f1":
            score = f1_score(y_valid, probabilities.argmax(axis=1), labels=[0, 1, 2],
                             average="macro", zero_division=0)
            better = best_score is None or score > best_score
        elif metric == "qwk":
            score = cohen_kappa_score(y_valid, probabilities.argmax(axis=1), weights="quadratic")
            # QWK is undefined if validation labels/predictions have no variation.
            if not np.isfinite(score):
                score = -1.0
            better = best_score is None or score > best_score
        else:
            score = log_loss(y_valid, probabilities, labels=[0, 1, 2])
            better = best_score is None or score < best_score
        if better:
            best_params, best_score = params, float(score)
    if best_params is None:
        raise RuntimeError(f"All {name} tuning candidates failed")
    return best_params, best_score


def fit_predict_proba(name, x_train, y_train, x_test, params=None, random_state=419, return_importance=False):
    if params is None:
        params = parameter_candidates(name)[len(parameter_candidates(name)) // 2]
    return _fit_predict_proba(name, x_train, y_train, x_test, params, random_state, return_importance)
