"""Data loading and validation utilities for the SONAR project."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

from sonar_prediction.config import DATA_URL, FEATURE_COUNT, MINE_LABEL, ROCK_LABEL, TARGET_COLUMN


def feature_columns() -> list[str]:
    """Return the 60 feature column names used by the project."""
    return [f"feature_{index}" for index in range(1, FEATURE_COUNT + 1)]


def download_dataset(output_path: str | Path, url: str = DATA_URL) -> Path:
    """Download the SONAR dataset to a local CSV file."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    urlretrieve(url, output)
    return output


def load_dataset(path_or_url: str | Path | None = None) -> pd.DataFrame:
    """Load the SONAR dataset from a local path or URL."""
    source = DATA_URL if path_or_url is None else path_or_url
    dataframe = pd.read_csv(source, header=None)
    return normalize_dataset(dataframe)


def normalize_dataset(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Rename columns and validate a raw SONAR dataframe."""
    expected_columns = FEATURE_COUNT + 1
    if dataframe.shape[1] != expected_columns:
        raise ValueError(
            f"Expected {expected_columns} columns, got {dataframe.shape[1]} columns. "
            "The SONAR dataset must have 60 features and 1 target label."
        )

    normalized = dataframe.copy()
    normalized.columns = feature_columns() + [TARGET_COLUMN]

    labels = set(normalized[TARGET_COLUMN].astype(str).str.strip().unique())
    valid_labels = {ROCK_LABEL, MINE_LABEL}
    invalid_labels = labels.difference(valid_labels)
    if invalid_labels:
        raise ValueError(f"Invalid target labels found: {sorted(invalid_labels)}")

    normalized[TARGET_COLUMN] = normalized[TARGET_COLUMN].astype(str).str.strip()
    numeric_part = normalized[feature_columns()].apply(pd.to_numeric, errors="coerce")
    if numeric_part.isna().any().any():
        raise ValueError("All 60 SONAR feature columns must contain numeric values.")

    normalized[feature_columns()] = numeric_part
    return normalized


def split_features_and_target(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split a normalized dataframe into feature matrix and target labels."""
    normalized = normalize_dataset(dataframe)
    features = normalized[feature_columns()]
    target = normalized[TARGET_COLUMN]
    return features, target


def parse_feature_values(values: str | Iterable[float]) -> np.ndarray:
    """Parse exactly 60 feature values from a comma separated string or iterable."""
    if isinstance(values, str):
        parts = [part.strip() for part in values.split(",") if part.strip()]
        parsed = [float(part) for part in parts]
    else:
        parsed = [float(value) for value in values]

    if len(parsed) != FEATURE_COUNT:
        raise ValueError(f"Expected {FEATURE_COUNT} feature values, got {len(parsed)}.")

    return np.asarray(parsed, dtype=float).reshape(1, -1)


def load_feature_values_from_json(input_file: str | Path) -> np.ndarray:
    """Load 60 feature values from a JSON file."""
    path = Path(input_file)
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)

    if isinstance(payload, dict):
        if "features" not in payload:
            raise ValueError("JSON input must contain a 'features' key.")
        values = payload["features"]
    else:
        values = payload

    return parse_feature_values(values)
