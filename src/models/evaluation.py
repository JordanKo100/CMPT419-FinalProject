"""Metrics and plots for Stage 3 walk-forward predictions."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
)


def _score(frame):
    y = frame.target_id.to_numpy(dtype=int)
    predicted = frame.predicted_class.to_numpy(dtype=int)
    probabilities = frame[["p_decrease", "p_maintain", "p_increase"]].to_numpy(dtype=float)
    probabilities = np.clip(probabilities, 1e-12, 1.0)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    one_hot = np.eye(3)[y]
    return {
        "n": len(frame),
        "accuracy": accuracy_score(y, predicted),
        "macro_f1": f1_score(y, predicted, labels=[0, 1, 2], average="macro", zero_division=0),
        "qwk": cohen_kappa_score(y, predicted, weights="quadratic"),
        "log_loss": log_loss(y, probabilities, labels=[0, 1, 2]),
        "brier": float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))),
    }


def summarize_predictions(predictions):
    if predictions.empty:
        return pd.DataFrame()
    keys = ["feature_configuration", "classifier", "central_bank", "test_year"]
    return pd.DataFrame([
        {**dict(zip(keys, values)), **_score(group)}
        for values, group in predictions.groupby(keys, sort=True)
    ])


def aggregate_importance(predictions):
    """Summarize importance in memory for plotting the combined models."""
    rows = []
    for row in predictions.itertuples(index=False):
        if row.feature_configuration != "all_factors":
            continue
        for feature, value in json.loads(row.feature_importance).items():
            rows.append({
                "feature_configuration": row.feature_configuration,
                "classifier": row.classifier,
                "central_bank": row.central_bank,
                "test_year": row.test_year,
                "feature": feature,
                "importance_method": row.feature_importance_method,
                "importance": value,
            })
    if not rows:
        return pd.DataFrame()
    detail = pd.DataFrame(rows)
    return detail.groupby(
        ["feature_configuration", "classifier", "central_bank", "feature", "importance_method"],
        as_index=False,
    ).agg(mean_importance=("importance", "mean"), std_importance=("importance", "std"),
         decisions=("importance", "size"))


def plot_feature_importance(importance, configuration, classifier, country, top_n=20, ax=None):
    import matplotlib.pyplot as plt
    selected = importance.loc[
        (importance.feature_configuration == configuration)
        & (importance.classifier == classifier)
        & (importance.central_bank == country)
    ]
    grouped = selected.groupby("feature").mean_importance.mean().sort_values().tail(top_n)
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 7))
    ax.barh(grouped.index, grouped.values, color="#386cb0")
    ax.set(title=f"{configuration}: {classifier} ({country})", xlabel="Mean normalized importance", ylabel="Feature")
    ax.grid(axis="x", alpha=0.25)
    return ax


def plot_confusion_matrix(predictions, configuration, classifier, country, ax=None):
    """Plot one model's out-of-fold confusion matrix, including empty classes."""
    import matplotlib.pyplot as plt
    selected = predictions.loc[
        (predictions.feature_configuration == configuration)
        & (predictions.classifier == classifier)
        & (predictions.central_bank == country)
    ]
    matrix = confusion_matrix(selected.target_id, selected.predicted_class, labels=[0, 1, 2])
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(matrix, cmap="Blues")
    ax.set(
        title=f"{configuration}\n{classifier} ({country})",
        xlabel="Predicted class",
        ylabel="Actual class",
        xticks=[0, 1, 2],
        yticks=[0, 1, 2],
        xticklabels=["Decrease", "Maintain", "Increase"],
        yticklabels=["Decrease", "Maintain", "Increase"],
    )
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(3):
        for column in range(3):
            ax.text(
                column, row, str(matrix[row, column]),
                ha="center", va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    return ax


