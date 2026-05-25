"""Model training, prediction, saving, and reporting utilities."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from sonar_prediction.config import (
    DEFAULT_RANDOM_STATE,
    DEFAULT_TEST_SIZE,
    LABEL_TO_NAME,
    MINE_LABEL,
    ROCK_LABEL,
)
from sonar_prediction.data import split_features_and_target


def build_model() -> LogisticRegression:
    """Create the Logistic Regression model used in this project."""
    return LogisticRegression(max_iter=1000)


def train_model(
    dataframe: pd.DataFrame,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[LogisticRegression, dict[str, object]]:
    """Train a Logistic Regression model and return the model with metrics."""
    features, target = split_features_and_target(dataframe)
    feature_values = features.to_numpy(dtype=float)
    target_values = target.to_numpy()

    x_train, x_test, y_train, y_test = train_test_split(
        feature_values,
        target_values,
        test_size=test_size,
        stratify=target,
        random_state=random_state,
    )

    model = build_model()
    model.fit(x_train, y_train)

    train_predictions = model.predict(x_train)
    test_predictions = model.predict(x_test)

    labels = [ROCK_LABEL, MINE_LABEL]
    metrics: dict[str, object] = {
        "train_accuracy": float(accuracy_score(y_train, train_predictions)),
        "test_accuracy": float(accuracy_score(y_test, test_predictions)),
        "test_size": test_size,
        "random_state": random_state,
        "label_order": labels,
        "confusion_matrix": confusion_matrix(y_test, test_predictions, labels=labels).tolist(),
        "classification_report": classification_report(
            y_test,
            test_predictions,
            labels=labels,
            target_names=[LABEL_TO_NAME[label] for label in labels],
            zero_division=0,
        ),
    }
    return model, metrics


def save_model(model: LogisticRegression, model_path: str | Path) -> Path:
    """Save a trained model to disk."""
    output = Path(model_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output)
    return output


def load_model(model_path: str | Path) -> LogisticRegression:
    """Load a trained model from disk."""
    return joblib.load(model_path)


def save_reports(metrics: dict[str, object], report_dir: str | Path) -> dict[str, Path]:
    """Save metrics, confusion matrix, and classification report."""
    output_dir = Path(report_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_json_path = output_dir / "metrics.json"
    confusion_matrix_path = output_dir / "confusion_matrix.csv"
    classification_report_path = output_dir / "classification_report.txt"

    serializable_metrics = dict(metrics)
    classification_text = str(serializable_metrics.pop("classification_report"))
    confusion_values = serializable_metrics.get("confusion_matrix", [])

    with metrics_json_path.open("w", encoding="utf-8") as file:
        json.dump(serializable_metrics, file, indent=2)

    pd.DataFrame(
        confusion_values,
        index=["actual_R", "actual_M"],
        columns=["predicted_R", "predicted_M"],
    ).to_csv(confusion_matrix_path)

    with classification_report_path.open("w", encoding="utf-8") as file:
        file.write(classification_text)
        file.write("\n")

    return {
        "metrics": metrics_json_path,
        "confusion_matrix": confusion_matrix_path,
        "classification_report": classification_report_path,
    }


def predict_label(model: LogisticRegression, features: np.ndarray) -> str:
    """Predict the raw label R or M for a single row of 60 features."""
    prediction = model.predict(features)
    return str(prediction[0])


def explain_prediction(label: str) -> str:
    """Convert the raw model label into a readable class name."""
    return LABEL_TO_NAME.get(label, "Unknown")


def verify_prediction(model: LogisticRegression, features: np.ndarray, expected_label: str) -> tuple[str, bool]:
    """Predict a label and check whether it matches the expected label."""
    expected = expected_label.strip().upper()
    prediction = predict_label(model, features).strip().upper()
    return prediction, prediction == expected
