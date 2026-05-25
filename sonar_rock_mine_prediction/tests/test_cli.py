import json
import subprocess
import sys
from pathlib import Path

from sonar_prediction.data import load_dataset
from sonar_prediction.model import save_model, train_model


def _create_trained_model(tmp_path):
    dataframe = load_dataset(Path("tests/fixtures/sample_sonar.csv"))
    model, _ = train_model(dataframe, test_size=0.25, random_state=1)
    model_path = tmp_path / "model.joblib"
    save_model(model, model_path)
    return model_path


def _create_input_file(tmp_path):
    input_path = tmp_path / "input.json"
    input_path.write_text(json.dumps({"features": [0.85] * 60}), encoding="utf-8")
    return input_path


def test_cli_predict_prints_prediction(tmp_path):
    model_path = _create_trained_model(tmp_path)
    input_path = _create_input_file(tmp_path)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "sonar_prediction.cli",
            "predict",
            "--model",
            str(model_path),
            "--input-file",
            str(input_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "Predicted label: M" in result.stdout
    assert "Prediction: Mine" in result.stdout


def test_cli_verify_checks_same_output(tmp_path):
    model_path = _create_trained_model(tmp_path)
    input_path = _create_input_file(tmp_path)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "sonar_prediction.cli",
            "verify",
            "--model",
            str(model_path),
            "--input-file",
            str(input_path),
            "--expected",
            "M",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert "Expected label: M" in result.stdout
    assert "Predicted label: M" in result.stdout
    assert "Output match: YES" in result.stdout


def test_cli_verify_returns_error_when_output_is_different(tmp_path):
    model_path = _create_trained_model(tmp_path)
    input_path = _create_input_file(tmp_path)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "sonar_prediction.cli",
            "verify",
            "--model",
            str(model_path),
            "--input-file",
            str(input_path),
            "--expected",
            "R",
        ],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 1
    assert "Output match: NO" in result.stdout
