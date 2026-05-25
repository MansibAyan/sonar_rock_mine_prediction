"""Project configuration values."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "undocumented/connectionist-bench/sonar/sonar.all-data"
)

FEATURE_COUNT = 60
TARGET_COLUMN = "target"
ROCK_LABEL = "R"
MINE_LABEL = "M"
LABEL_TO_NAME = {
    ROCK_LABEL: "Rock",
    MINE_LABEL: "Mine",
}

DEFAULT_DATA_PATH = Path("data/sonar.csv")
DEFAULT_MODEL_DIR = Path("models")
DEFAULT_REPORT_DIR = Path("reports")
DEFAULT_MODEL_PATH = DEFAULT_MODEL_DIR / "sonar_logistic_regression.joblib"
DEFAULT_RANDOM_STATE = 1
DEFAULT_TEST_SIZE = 0.1
