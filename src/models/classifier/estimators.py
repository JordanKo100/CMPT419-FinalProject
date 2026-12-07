"""Fixed-default probabilistic classifier backends for Stage 3."""
import warnings

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CLASSIFIER_NAMES = ("logistic", "lightgbm", "xgboost", "ordinal_probit")


def _prepare(x_train, x_test):
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    train = imputer.fit_transform(x_train)
    test = imputer.transform(x_test)
    return (pd.DataFrame(train, columns=x_train.columns, index=x_train.index),
            pd.DataFrame(test, columns=x_test.columns, index=x_test.index))


def _align_probabilities(raw, classes):
    probabilities = np.zeros((len(raw), 3), dtype=float)
    for index, label in enumerate(classes):
        probabilities[:, int(label)] = raw[:, index]
    probabilities = np.clip(probabilities, 1e-12, None)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return probabilities


def fit_predict_proba(name, x_train, y_train, x_test, random_state=419, return_importance=False):
    """Fit using fixed estimator defaults and return three-class probabilities."""
    if name not in CLASSIFIER_NAMES:
        raise ValueError(f"Unknown classifier {name!r}; choose from {CLASSIFIER_NAMES}")
    x_train, x_test = _prepare(x_train, x_test)
    if name == "logistic":
        estimator = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=3000, random_state=random_state),
        )
        estimator.fit(x_train, y_train)
        raw = estimator.predict_proba(x_test)
        classes = estimator[-1].classes_
        values = np.abs(estimator[-1].coef_).mean(axis=0)
        method = "mean_absolute_standardized_coefficient"
    elif name == "lightgbm":
        try:
            from lightgbm import LGBMClassifier
        except ImportError as exc:
            raise ImportError("Install lightgbm to run the LightGBM configuration") from exc
        estimator = LGBMClassifier(objective="multiclass", random_state=random_state, n_jobs=-1, verbosity=-1, importance_type="gain")
        estimator.fit(x_train, y_train)
        raw, classes = estimator.predict_proba(x_test), estimator.classes_
        values, method = estimator.feature_importances_, "gain"
    elif name == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ImportError("Install xgboost to run the XGBoost configuration") from exc
        estimator = XGBClassifier(
            objective="multi:softprob", num_class=3, random_state=random_state,
            n_jobs=-1, eval_metric="mlogloss", importance_type="gain", learning_rate = 0.01
        )
        estimator.fit(x_train, y_train)
        raw, classes = estimator.predict_proba(x_test), estimator.classes_
        values, method = estimator.feature_importances_, "gain"
    else:
        try:
            from statsmodels.miscmodels.ordinal_model import OrderedModel
            from statsmodels.tools.sm_exceptions import HessianInversionWarning
        except ImportError as exc:
            raise ImportError("Install statsmodels to run the ordinal probit configuration") from exc
        scaler = StandardScaler().fit(x_train)
        train_scaled, test_scaled = scaler.transform(x_train), scaler.transform(x_test)
        model = OrderedModel(np.asarray(y_train, dtype=int), train_scaled, distr="probit")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=HessianInversionWarning)
            fitted = model.fit(method="bfgs", maxiter=500, disp=False)
        raw = np.asarray(fitted.model.predict(fitted.params, exog=test_scaled))
        if not np.isfinite(raw).all():
            raise RuntimeError("Ordinal probit returned non-finite probabilities")
        classes = np.arange(raw.shape[1])
        values, method = np.abs(np.asarray(fitted.params[:x_train.shape[1]])), "absolute_standardized_coefficient"
    probabilities = _align_probabilities(raw, classes)
    if not return_importance:
        return probabilities
    values = np.nan_to_num(np.asarray(values, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    total = values.sum()
    if total:
        values /= total
    return probabilities, method, dict(zip(x_train.columns, values.tolist()))
