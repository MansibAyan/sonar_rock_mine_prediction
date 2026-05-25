from pathlib import Path

from sonar_prediction.data import load_dataset, parse_feature_values
from sonar_prediction.model import explain_prediction, predict_label, train_model, verify_prediction


def test_train_model_returns_expected_metrics():
    dataframe = load_dataset(Path("tests/fixtures/sample_sonar.csv"))
    model, metrics = train_model(dataframe, test_size=0.25, random_state=1)

    assert metrics["train_accuracy"] == 1.0
    assert metrics["test_accuracy"] == 1.0
    assert metrics["confusion_matrix"] == [[2, 0], [0, 1]] or metrics["confusion_matrix"] == [[1, 0], [0, 2]]
    assert hasattr(model, "predict")


def test_verify_prediction_detects_matching_output():
    dataframe = load_dataset(Path("tests/fixtures/sample_sonar.csv"))
    model, _ = train_model(dataframe, test_size=0.25, random_state=1)
    features = parse_feature_values(",".join(["0.85"] * 60))

    predicted_label = predict_label(model, features)
    readable_label = explain_prediction(predicted_label)
    verified_label, is_match = verify_prediction(model, features, "M")

    assert predicted_label == "M"
    assert readable_label == "Mine"
    assert verified_label == "M"
    assert is_match is True
