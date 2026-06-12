"""Airline delay prediction — paths and hyperparameters."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = ROOT / "artifacts"
DATA_PATH = ARTIFACTS_DIR / "flights.parquet"
MODEL_PATH = ARTIFACTS_DIR / "best_model.keras"
PIPELINE_PATH = ARTIFACTS_DIR / "preprocess_pipeline.joblib"
META_PATH = ARTIFACTS_DIR / "meta.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

TARGET_RECORDS = 539_383
DELAY_THRESHOLD_MIN = 15
DELAYED_CLASS = 1

CATEGORICAL_COLS = ["carrier", "origin", "dest"]
NUMERIC_COLS = [
    "month",
    "day_of_week",
    "scheduled_dep_hour",
    "scheduled_arr_hour",
    "distance",
    "origin_congestion",
    "weather_risk",
]
FEATURE_COLS = CATEGORICAL_COLS + NUMERIC_COLS

API_HOST = "0.0.0.0"
API_PORT = 8000

# Training defaults (override with CLI flags)
TEST_SIZE = 0.15
VAL_SIZE = 0.15
RANDOM_STATE = 42
CV_FOLDS = 3
NN_EPOCHS = 8
NN_BATCH_SIZE = 1024
NN_LEARNING_RATE = 1e-3
