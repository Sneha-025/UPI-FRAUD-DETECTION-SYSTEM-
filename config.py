"""Application configuration for the UPI fraud simulation."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
RAW_DATA_PATH = RAW_DATA_DIR / "upi_transactions.csv"
PROCESSED_DATA_PATH = PROCESSED_DATA_DIR / "engineered_transactions.csv"
MODEL_PATH = MODEL_DIR / "fraud_model.pkl"
PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.pkl"
ANOMALY_MODEL_PATH = MODEL_DIR / "anomaly_model.pkl"
METRICS_PATH = MODEL_DIR / "metrics.json"
DATABASE_PATH = Path(os.getenv("UPI_DATABASE_PATH", PROCESSED_DATA_DIR / "transactions.db"))

RANDOM_STATE = 42
DEFAULT_DATASET_SIZE = 50_000
APPROVE_MAX_PROBABILITY = float(os.getenv("UPI_APPROVE_MAX_PROBABILITY", "0.30"))
STEP_UP_MAX_PROBABILITY = float(os.getenv("UPI_STEP_UP_MAX_PROBABILITY", "0.70"))
LOW_VALUE_AMOUNT = float(os.getenv("UPI_LOW_VALUE_AMOUNT", "1000"))
MAX_BATCH_SIZE = 100

if not 0 <= APPROVE_MAX_PROBABILITY < STEP_UP_MAX_PROBABILITY <= 1:
    raise ValueError("Risk thresholds must satisfy 0 <= approve < step-up <= 1.")
if LOW_VALUE_AMOUNT < 0:
    raise ValueError("LOW_VALUE_AMOUNT must be non-negative.")
