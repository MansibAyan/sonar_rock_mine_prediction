from pathlib import Path

import pandas as pd
import pytest

from sonar_prediction.data import feature_columns, load_dataset, normalize_dataset, parse_feature_values


def test_load_dataset_has_60_features_and_target():
    data_path = Path("tests/fixtures/sample_sonar.csv")
    dataframe = load_dataset(data_path)

    assert dataframe.shape == (12, 61)
    assert dataframe.columns.tolist() == feature_columns() + ["target"]
    assert set(dataframe["target"].unique()) == {"R", "M"}


def test_parse_feature_values_accepts_exactly_60_numbers():
    values = ",".join(str(round(index / 100, 2)) for index in range(60))
    parsed = parse_feature_values(values)

    assert parsed.shape == (1, 60)


def test_parse_feature_values_rejects_wrong_length():
    with pytest.raises(ValueError, match="Expected 60 feature values"):
        parse_feature_values("0.1,0.2,0.3")


def test_normalize_dataset_rejects_bad_label():
    dataframe = pd.read_csv("tests/fixtures/sample_sonar.csv", header=None)
    dataframe.iloc[0, 60] = "BAD"

    with pytest.raises(ValueError, match="Invalid target labels"):
        normalize_dataset(dataframe)
