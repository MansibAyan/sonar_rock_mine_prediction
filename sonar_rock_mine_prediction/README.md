# SONAR Rock vs Mine Prediction

This repository contains a complete Python machine learning project for predicting whether an underwater object is a rock or a mine from SONAR signal readings.

The project follows the common beginner workflow shown in the video project named `SONAR Rock vs Mine Prediction with Python`. It uses the UCI Connectionist Bench Sonar Mines vs Rocks dataset and trains a Logistic Regression classifier.

## Project features

1. Downloads the SONAR dataset from UCI.
2. Validates that every row has 60 numeric features and one target label.
3. Trains a Logistic Regression model.
4. Saves the trained model and metrics.
5. Predicts from a single row of 60 SONAR values.
6. Checks automatically whether the prediction output matches an expected label.
7. Includes Pytest tests and GitHub Actions for automatic checking after every push.

## Dataset

The original dataset has 208 rows and 60 numeric features. The target label is `R` for rock and `M` for mine.

The official UCI dataset page explains that each pattern contains 60 values from SONAR returns, and the label is `R` for rock or `M` for mine.

## Folder structure

```text
sonar_rock_mine_prediction/
  .github/workflows/python-ci.yml
  data/sample_sonar_input.json
  src/sonar_prediction/__init__.py
  src/sonar_prediction/config.py
  src/sonar_prediction/data.py
  src/sonar_prediction/model.py
  src/sonar_prediction/cli.py
  tests/fixtures/sample_sonar.csv
  tests/test_cli.py
  tests/test_data.py
  tests/test_model.py
  main.py
  requirements.txt
  pyproject.toml
  README.md
  LICENSE
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

On Windows PowerShell, use this activation command instead:

```powershell
.venv\Scripts\Activate.ps1
```

## Download the dataset

```bash
sonar-predictor download --output data/sonar.csv
```

You can also skip the download command. The training command can read directly from the UCI URL when internet is available.

## Train the model

```bash
sonar-predictor train --data data/sonar.csv --model-dir models --report-dir reports
```

Expected generated files:

```text
models/sonar_logistic_regression.joblib
reports/metrics.json
reports/confusion_matrix.csv
reports/classification_report.txt
```

## Predict one sample

```bash
sonar-predictor predict --model models/sonar_logistic_regression.joblib --input-file data/sample_sonar_input.json
```

The command prints the predicted class as `Rock` or `Mine`.

## Check whether the output is the same as expected

Use the `verify` command. It exits with code `0` if the predicted label matches the expected label. It exits with code `1` if the output is different.

```bash
sonar-predictor verify --model models/sonar_logistic_regression.joblib --input-file data/sample_sonar_input.json --expected M
```

Example successful output:

```text
Expected label: M
Predicted label: M
Output match: YES
```

## Run all automatic checks

```bash
pytest
```

GitHub Actions will also run these tests automatically after you upload this project to GitHub.

## Quick beginner run

The `main.py` file provides a simple entry point.

```bash
python main.py download --output data/sonar.csv
python main.py train --data data/sonar.csv
python main.py predict --model models/sonar_logistic_regression.joblib --input-file data/sample_sonar_input.json
```

## Notes

This is an educational machine learning project. It should not be used as a real mine detection or maritime safety system.
