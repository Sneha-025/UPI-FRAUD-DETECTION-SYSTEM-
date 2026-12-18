"""Leakage-safe transaction features derived only from prior activity."""

from collections import defaultdict, deque
from typing import Any

import numpy as np
import pandas as pd

from src.data_generator import _CITIES, _distance_km

CATEGORICAL_FEATURES = (
    "merchant_category",
    "upi_provider",
    "sender_location",
    "receiver_location",
)
NUMERICAL_FEATURES = (
    "amount",
    "location_distance",
    "is_new_device",
    "is_new_receiver",
    "transaction_count_last_1h",
    "transaction_count_last_24h",
    "avg_transaction_amount_user",
    "median_transaction_amount_user",
    "amount_to_median_ratio",
    "weekend_indicator",
    "night_transaction_indicator",
    "new_receiver_indicator",
    "new_device_indicator",
    "previous_location_distance",
    "unusual_spending_indicator",
    "user_transaction_frequency",
)
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERICAL_FEATURES


def engineer_features(transactions: pd.DataFrame) -> pd.DataFrame:
    """Add per-sender rolling features using events strictly before each row."""
    required = {
        "sender_id",
        "timestamp",
        "amount",
        "sender_location",
        *CATEGORICAL_FEATURES,
        "location_distance",
        "is_new_device",
        "is_new_receiver",
    }
    missing = required.difference(transactions.columns)
    if missing:
        raise ValueError(f"Missing columns required for feature engineering: {sorted(missing)}")

    frame = transactions.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce", utc=True)
    if frame["timestamp"].isna().any():
        raise ValueError("Timestamps must be valid before feature engineering.")
    frame = frame.sort_values(["timestamp"], kind="stable").reset_index(drop=True)

    history_columns = (
        "transaction_count_last_1h",
        "transaction_count_last_24h",
        "avg_transaction_amount_user",
        "median_transaction_amount_user",
        "amount_to_median_ratio",
        "weekend_indicator",
        "night_transaction_indicator",
        "new_receiver_indicator",
        "new_device_indicator",
        "previous_location_distance",
        "unusual_spending_indicator",
        "user_transaction_frequency",
    )
    values: dict[str, np.ndarray] = {
        column: np.zeros(len(frame), dtype=float) for column in history_columns
    }
    city_names = list(_CITIES)
    city_to_index = {city: index for index, city in enumerate(city_names)}
    city_latitudes = np.array([_CITIES[city][0] for city in city_names])
    city_longitudes = np.array([_CITIES[city][1] for city in city_names])

    for _, group in frame.groupby("sender_id", sort=False):
        recent: deque[tuple[pd.Timestamp, float]] = deque()
        all_prior_amounts: list[float] = []
        prior_location: str | None = None
        for row_index, row in group.iterrows():
            timestamp = row["timestamp"]
            one_hour_ago = timestamp - pd.Timedelta(hours=1)
            day_ago = timestamp - pd.Timedelta(hours=24)
            while recent and recent[0][0] < day_ago:
                recent.popleft()
            one_hour_count = sum(event_time >= one_hour_ago for event_time, _ in recent)
            day_count = len(recent)

            amount = float(row["amount"])
            prior_median = float(np.median(all_prior_amounts)) if all_prior_amounts else 0.0
            prior_average = float(np.mean(all_prior_amounts)) if all_prior_amounts else 0.0
            values["transaction_count_last_1h"][row_index] = one_hour_count
            values["transaction_count_last_24h"][row_index] = day_count
            values["avg_transaction_amount_user"][row_index] = prior_average
            values["median_transaction_amount_user"][row_index] = prior_median
            values["amount_to_median_ratio"][row_index] = (
                amount / prior_median if prior_median > 0 else 1.0
            )
            values["weekend_indicator"][row_index] = float(timestamp.day_of_week >= 5)
            values["night_transaction_indicator"][row_index] = float(
                timestamp.hour < 6 or timestamp.hour >= 23
            )
            values["new_receiver_indicator"][row_index] = float(row["is_new_receiver"])
            values["new_device_indicator"][row_index] = float(row["is_new_device"])
            values["unusual_spending_indicator"][row_index] = float(
                prior_median > 0 and amount > max(prior_median * 3.0, 5_000.0)
            )
            values["user_transaction_frequency"][row_index] = day_count

            if prior_location in city_to_index and row["sender_location"] in city_to_index:
                previous_index = city_to_index[prior_location]
                current_index = city_to_index[row["sender_location"]]
                distance = _distance_km(
                    np.array([city_latitudes[previous_index]]),
                    np.array([city_longitudes[previous_index]]),
                    np.array([city_latitudes[current_index]]),
                    np.array([city_longitudes[current_index]]),
                )[0]
                values["previous_location_distance"][row_index] = float(distance)

            recent.append((timestamp, amount))
            all_prior_amounts.append(amount)
            prior_location = str(row["sender_location"])

    for column, column_values in values.items():
        frame[column] = column_values
    return frame


def features_for_transaction(
    transaction: dict[str, Any],
    history: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Create one feature row from a new transaction and its prior raw history."""
    current = dict(transaction)
    current_timestamp = pd.to_datetime(current["timestamp"], utc=True)
    current["timestamp"] = current_timestamp
    prior = pd.DataFrame() if history is None else history.copy()
    if not prior.empty:
        prior["timestamp"] = pd.to_datetime(prior["timestamp"], utc=True)
        prior = prior.loc[
            (prior["sender_id"] == current["sender_id"])
            & (prior["timestamp"] < current_timestamp)
        ]
    combined = pd.concat([prior, pd.DataFrame([current])], ignore_index=True, sort=False)
    engineered = engineer_features(combined)
    result = engineered.loc[
        engineered["transaction_id"] == current["transaction_id"], list(FEATURE_COLUMNS)
    ]
    if len(result) != 1:
        raise ValueError("Unable to isolate the engineered features for this transaction.")
    return result.reset_index(drop=True)
