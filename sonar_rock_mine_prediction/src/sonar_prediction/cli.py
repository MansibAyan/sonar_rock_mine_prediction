"""Command line interface for the SONAR Rock vs Mine project."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sonar_prediction.config import (
    DEFAULT_DATA_PATH,
    DEFAULT_MODEL_DIR,
    DEFAULT_MODEL_PATH,
    DEFAULT_RANDOM_STATE,
    DEFAULT_REPORT_DIR,
    DEFAULT_TEST_SIZE,
)
from sonar_prediction.data import download_dataset, load_dataset, load_feature_values_from_json, parse_feature_values
from sonar_prediction.model import (
    explain_prediction,
    load_model,
    predict_label,
    save_model,
    save_reports,
    train_model,
    verify_prediction,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the command line parser."""
    parser = argparse.ArgumentParser(
        prog="sonar-predictor",
        description="Train and run a SONAR Rock vs Mine prediction model.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    download_parser = subparsers.add_parser("download", help="Download the SONAR dataset.")
    download_parser.add_argument("--output", default=str(DEFAULT_DATA_PATH), help="Output CSV file path.")

    train_parser = subparsers.add_parser("train", help="Train the model.")
    train_parser.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="Dataset CSV path or URL.")
    train_parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR), help="Directory to save the model.")
    train_parser.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR), help="Directory to save reports.")
    train_parser.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE, help="Test split size.")
    train_parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE, help="Random state.")

    predict_parser = subparsers.add_parser("predict", help="Predict one SONAR sample.")
    predict_parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Trained model path.")
    predict_input_group = predict_parser.add_mutually_exclusive_group(required=True)
    predict_input_group.add_argument("--features", help="Comma separated 60 feature values.")
    predict_input_group.add_argument("--input-file", help="JSON file containing 60 feature values.")

    verify_parser = subparsers.add_parser("verify", help="Check prediction output against an expected label.")
    verify_parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="Trained model path.")
    verify_input_group = verify_parser.add_mutually_exclusive_group(required=True)
    verify_input_group.add_argument("--features", help="Comma separated 60 feature values.")
    verify_input_group.add_argument("--input-file", help="JSON file containing 60 feature values.")
    verify_parser.add_argument("--expected", required=True, choices=["R", "M", "r", "m"], help="Expected label.")

    return parser


def _feature_array_from_args(args: argparse.Namespace):
    if args.input_file:
        return load_feature_values_from_json(args.input_file)
    return parse_feature_values(args.features)


def handle_download(args: argparse.Namespace) -> int:
    """Handle the download command."""
    output = download_dataset(args.output)
    print(f"Dataset saved to: {output}")
    return 0


def handle_train(args: argparse.Namespace) -> int:
    """Handle the train command."""
    dataframe = load_dataset(args.data)
    model, metrics = train_model(
        dataframe,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    model_path = Path(args.model_dir) / "sonar_logistic_regression.joblib"
    saved_model_path = save_model(model, model_path)
    report_paths = save_reports(metrics, args.report_dir)

    print(f"Training accuracy: {metrics['train_accuracy']:.4f}")
    print(f"Test accuracy: {metrics['test_accuracy']:.4f}")
    print(f"Model saved to: {saved_model_path}")
    print(f"Metrics saved to: {report_paths['metrics']}")
    print(f"Confusion matrix saved to: {report_paths['confusion_matrix']}")
    print(f"Classification report saved to: {report_paths['classification_report']}")
    return 0


def handle_predict(args: argparse.Namespace) -> int:
    """Handle the predict command."""
    model = load_model(args.model)
    features = _feature_array_from_args(args)
    label = predict_label(model, features)
    class_name = explain_prediction(label)

    print(f"Predicted label: {label}")
    print(f"Prediction: {class_name}")
    return 0


def handle_verify(args: argparse.Namespace) -> int:
    """Handle the verify command."""
    model = load_model(args.model)
    features = _feature_array_from_args(args)
    predicted_label, is_match = verify_prediction(model, features, args.expected)
    expected_label = args.expected.strip().upper()

    print(f"Expected label: {expected_label}")
    print(f"Predicted label: {predicted_label}")
    print(f"Output match: {'YES' if is_match else 'NO'}")
    return 0 if is_match else 1


def main(argv: list[str] | None = None) -> int:
    """Run the command line interface."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "download":
            return handle_download(args)
        if args.command == "train":
            return handle_train(args)
        if args.command == "predict":
            return handle_predict(args)
        if args.command == "verify":
            return handle_verify(args)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
