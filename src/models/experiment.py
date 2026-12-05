"""Run the Stage 3 model/configuration comparison."""
from pathlib import Path

import pandas as pd

from .classifier.estimators import CLASSIFIER_NAMES
from .classifier.walk_forward import predict_walk_forward
from .data import feature_configurations, load_communication_features, load_decisions
from .evaluation import (
    aggregate_importance,
    summarize_predictions,
)


def run_experiment(data_dir="data/processed", output_dir="results/classifier",
                   communication_path=None, test_start_year=2023,
                   classifier_names=CLASSIFIER_NAMES, random_state=419):
    decisions = load_decisions(data_dir)
    sentiment = None
    sentiment_features = None
    if communication_path:
        communication_path = Path(communication_path)
        if communication_path.exists():
            sentiment, sentiment_features = load_communication_features(communication_path)
        else:
            raise FileNotFoundError(f"Communication features not found: {communication_path}")
    model_frame, configurations = feature_configurations(decisions, sentiment, sentiment_features)
    prediction_frames = []
    for country, country_frame in model_frame.groupby("central_bank", sort=True):
        country_frame = country_frame.sort_values("date").reset_index(drop=True)
        for configuration, features in configurations.items():
            for classifier in classifier_names:
                prediction_frames.append(predict_walk_forward(
                    frame=country_frame,
                    feature_names=features,
                    model_name=configuration,
                    classifier_name=classifier,
                    start_test_year=test_start_year,
                    random_state=random_state,
                ))
    predictions = pd.concat(prediction_frames, ignore_index=True)
    if predictions.empty:
        raise RuntimeError("No predictions were produced; check test_start_year and available history")
    metrics = summarize_predictions(predictions)
    importance = aggregate_importance(predictions)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions.drop(columns="feature_importance").to_csv(
        output_dir / "out_of_fold_predictions.csv", index=False
    )
    metrics.to_csv(output_dir / "yearly_model_metrics.csv", index=False)
    return predictions, metrics, importance
