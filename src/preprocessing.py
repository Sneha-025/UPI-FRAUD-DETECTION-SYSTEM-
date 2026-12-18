"""Data cleaning, splitting, and reusable sklearn preprocessing components."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import RANDOM_STATE
from src.feature_engineering import FEATURE_COLUMNS, CATEGORICAL_FEATURES, NUMERICAL_FEATURES


def clean_transactions(transactions: pd.DataFrame) -> pd.DataFrame:
    """Normalize required data and remove invalid or duplicate transaction rows."""
    required = {
        "transaction_id",
        "sender_id",
        "receiver_id",
        "amount",
        "timestamp",
        "merchant_category",
        "upi_provider",
        "device_id",
        "sender_location",
        "receiver_location",
        "location_distance",
        "is_new_device",
        "is_new_receiver",
        "is_fraud",
    }
    missing = required.difference(transactions.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    frame = transactions.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce", utc=True)
    frame["amount"] = pd.to_numeric(frame["amount"], errors="coerce")
    frame["location_distance"] = pd.to_numeric(frame["location_distance"], errors="coerce")
    frame["is_fraud"] = pd.to_numeric(frame["is_fraud"], errors="coerce")
    frame = frame.dropna(
        subset=["transaction_id", "sender_id", "receiver_id", "timestamp", "amount", "is_fraud"]
    )
    frame = frame.loc[(frame["amount"] > 0) & frame["is_fraud"].isin([0, 1])]
    frame = frame.drop_duplicates(subset=["transaction_id"], keep="first")
    for column in CATEGORICAL_FEATURES:
        frame[column] = frame[column].fillna("unknown").astype(str)
    distance_median = frame["location_distance"].median()
    frame["location_distance"] = frame["location_distance"].fillna(
        distance_median if pd.notna(distance_median) else 0.0
    )
    for column in ("is_new_device", "is_new_receiver"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0).astype(int)
    return frame.sort_values("timestamp", kind="stable").reset_index(drop=True)


def outlier_summary(transactions: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    """Return IQR-based outlier counts for review without dropping valid large transfers."""
    summary: dict[str, dict[str, float | int]] = {}
    for column in ("amount", "location_distance"):
        values = pd.to_numeric(transactions[column], errors="coerce").dropna()
        if values.empty:
            summary[column] = {"lower_bound": 0.0, "upper_bound": 0.0, "outlier_count": 0}
            continue
        first_quartile, third_quartile = values.quantile([0.25, 0.75])
        spread = third_quartile - first_quartile
        lower_bound = float(first_quartile - 1.5 * spread)
        upper_bound = float(third_quartile + 1.5 * spread)
        summary[column] = {
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
            "outlier_count": int(((values < lower_bound) | (values > upper_bound)).sum()),
        }
    return summary


def split_features(
    engineered: pd.DataFrame,
    test_size: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split model inputs and labels with stratification and no target columns."""
    if "is_fraud" not in engineered:
        raise ValueError("Training data must include the is_fraud target.")
    if engineered["is_fraud"].nunique() != 2:
        raise ValueError("Training data must contain both fraud and legitimate examples.")
    return train_test_split(
        engineered.loc[:, list(FEATURE_COLUMNS)],
        engineered["is_fraud"].astype(int),
        test_size=test_size,
        stratify=engineered["is_fraud"],
        random_state=RANDOM_STATE,
    )


def build_preprocessor() -> ColumnTransformer:
    """Build serializable imputing, scaling, and one-hot encoding transforms."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, list(NUMERICAL_FEATURES)),
            ("categorical", categorical_pipeline, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
    )
