"""Forecast metrics and plotting helpers."""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, log_loss


def _score(frame):
    y, pred = frame.target_id.to_numpy(), frame.predicted_class.to_numpy()
    probs = frame[["p_decrease", "p_maintain", "p_increase"]].to_numpy()
    probs = np.clip(probs, 1e-9, 1)
    probs /= probs.sum(axis=1, keepdims=True)
    onehot = np.eye(3)[y]
    return {"n": len(frame), "accuracy": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0),
        "qwk": cohen_kappa_score(y, pred, weights="quadratic"),
        "log_loss": log_loss(y, probs, labels=[0, 1, 2]),
        "brier": float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))}


def summarize_predictions(predictions):
    rows = []
    for (model, fold), group in predictions.groupby(["model", "fold_start_year"]):
        banks = sorted(group.central_bank.astype(str).unique())
        scopes = [(banks[0], group)] if len(banks) == 1 else [
            ("pooled", group), *[(str(bank), bank_rows) for bank, bank_rows in group.groupby("central_bank")]
        ]
        for scope, subset in scopes:
            rows.append({"model": model, "fold_start_year": fold, "scope": scope, **_score(subset)})
    return pd.DataFrame(rows)


def summarize_folds(metrics):
    measures = ["accuracy", "macro_f1", "qwk", "log_loss", "brier"]
    return metrics.groupby(["model", "scope"], as_index=False).agg(
        folds=("fold_start_year", "nunique"), n=("n", "sum"), **{m: (m, "mean") for m in measures})


def plot_metric_comparison(summary, metric="macro_f1", scope="pooled", ax=None, lower_is_better=False):
    """Bar chart of average fold metric, ordered from strongest to weakest."""
    import matplotlib.pyplot as plt
    data = summary.loc[summary.scope == scope].sort_values(metric, ascending=lower_is_better)
    if ax is None:
        _, ax = plt.subplots(figsize=(11, 5))
    ax.bar(data.model, data[metric], color="#386cb0")
    ax.set(title=f"{metric.replace('_', ' ').title()} ({scope})", ylabel=metric, xlabel="Model")
    ax.tick_params(axis="x", labelrotation=35)
    ax.grid(axis="y", alpha=.25)
    return ax


def plot_yearly_metric(metrics, metric="macro_f1", scope="pooled", ax=None):
    """Line chart of out-of-fold performance across test years."""
    import matplotlib.pyplot as plt
    data = metrics.loc[metrics.scope == scope]
    if ax is None:
        _, ax = plt.subplots(figsize=(11, 5))
    for model, group in data.groupby("model"):
        group = group.sort_values("fold_start_year")
        ax.plot(group.fold_start_year, group[metric], marker="o", label=model)
    ax.set(title=f"Year-by-year {metric.replace('_', ' ')} ({scope})", xlabel="Test year", ylabel=metric)
    ax.grid(alpha=.25)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    return ax


def plot_confidence_calibration(predictions, model, ax=None):
    """Reliability diagram for top-class confidence, with equal-width bins."""
    import matplotlib.pyplot as plt
    frame = predictions.loc[predictions.model == model]
    p = frame[["p_decrease", "p_maintain", "p_increase"]].to_numpy()
    predicted = frame.predicted_class.to_numpy(dtype=int)
    # For cost-sensitive predictions this is the probability of the chosen
    # action, which may differ from the largest class probability.
    confidence = p[np.arange(len(p)), predicted]
    correct = (predicted == frame.target_id.to_numpy()).astype(float)
    edges = np.linspace(0.0, 1.0, 11)
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confidence >= lo) & ((confidence < hi) if hi < 1 else (confidence <= hi))
        if mask.any():
            xs.append(confidence[mask].mean())
            ys.append(correct[mask].mean())
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Ideal")
    ax.plot(xs, ys, marker="o", label=model)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted confidence", ylabel="Observed accuracy", title="Confidence calibration")
    ax.grid(alpha=.25)
    ax.legend()
    return ax


def plot_confusion_matrix(predictions, model, ax=None):
    """Plot out-of-fold confusion counts for the selected model."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
    frame = predictions.loc[predictions.model == model]
    matrix = confusion_matrix(frame.target_id, frame.predicted_class, labels=[0, 1, 2])
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    display = ConfusionMatrixDisplay(matrix, display_labels=["Decrease", "Maintain", "Increase"])
    display.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(f"Out-of-fold predictions: {model}")
    return ax



def plot_feature_importance(importance, model, top_n=20, ax=None):
    """Plot normalized native importance for one selected fitted model family."""
    import matplotlib.pyplot as plt
    data = importance.loc[importance.model == model]
    grouped = data.groupby("feature")["mean_importance"].agg(["mean", "std"])
    grouped = grouped.sort_values("mean", ascending=False).head(top_n).sort_values("mean")
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 7))
    errors = grouped["std"].fillna(0)
    ax.barh(grouped.index, grouped["mean"], xerr=errors, color="#386cb0", alpha=.9)
    method = ", ".join(sorted(data.importance_method.unique()))
    ax.set(title=f"Feature importance: {model}",
           xlabel=f"Normalized importance ({method}; error bars: ±1 SD across test years)",
           ylabel="Input feature")
    ax.grid(axis="x", alpha=.25)
    return ax
