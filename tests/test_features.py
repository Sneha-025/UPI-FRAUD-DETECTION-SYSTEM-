import pandas as pd

from src.data_generator import generate_transactions
from src.feature_engineering import engineer_features
from src.preprocessing import clean_transactions


def _transactions() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "transaction_id": "first",
                "sender_id": "alice",
                "receiver_id": "shop",
                "device_id": "device_alice",
                "amount": 100.0,
                "timestamp": "2025-01-01T00:00:00Z",
                "merchant_category": "groceries",
                "upi_provider": "Provider_A",
                "sender_location": "Mumbai",
                "receiver_location": "Mumbai",
                "location_distance": 2.0,
                "is_new_device": 0,
                "is_new_receiver": 1,
                "is_fraud": 0,
            },
            {
                "transaction_id": "second",
                "sender_id": "alice",
                "receiver_id": "friend",
                "amount": 600.0,
                "timestamp": "2025-01-01T00:30:00Z",
                "merchant_category": "peer_to_peer",
                "upi_provider": "Provider_A",
                "sender_location": "Delhi",
                "receiver_location": "Mumbai",
                "location_distance": 1_100.0,
                "is_new_device": 1,
                "is_new_receiver": 1,
                "is_fraud": 1,
            },
            {
                "transaction_id": "later",
                "sender_id": "alice",
                "receiver_id": "shop",
                "amount": 9_000.0,
                "timestamp": "2025-01-03T02:00:00Z",
                "merchant_category": "shopping",
                "upi_provider": "Provider_B",
                "sender_location": "Bengaluru",
                "receiver_location": "Mumbai",
                "location_distance": 900.0,
                "is_new_device": 0,
                "is_new_receiver": 0,
                "is_fraud": 0,
            },
        ]
    )


def test_historical_features_exclude_current_transaction() -> None:
    engineered = engineer_features(_transactions()).set_index("transaction_id")
    current = engineered.loc["second"]
    assert current["transaction_count_last_1h"] == 1
    assert current["transaction_count_last_24h"] == 1
    assert current["median_transaction_amount_user"] == 100
    assert current["amount_to_median_ratio"] == 6
    assert current["previous_location_distance"] > 0


def test_future_transaction_changes_do_not_change_prior_features() -> None:
    original = engineer_features(_transactions()).set_index("transaction_id")
    changed_data = _transactions()
    changed_data.loc[2, "amount"] = 200_000
    changed_data.loc[2, "is_fraud"] = 1
    changed = engineer_features(changed_data).set_index("transaction_id")
    assert original.loc["second", "amount_to_median_ratio"] == changed.loc[
        "second", "amount_to_median_ratio"
    ]
    assert original.loc["second", "transaction_count_last_24h"] == changed.loc[
        "second", "transaction_count_last_24h"
    ]


def test_data_generator_is_reproducible_and_has_expected_schema() -> None:
    first = generate_transactions(500, random_state=7)
    second = generate_transactions(500, random_state=7)
    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 500
    assert first["is_fraud"].nunique() == 2
    assert {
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
        "ip_address",
        "location_distance",
        "is_new_device",
        "is_new_receiver",
        "is_fraud",
    }.issubset(first.columns)


def test_preprocessing_handles_missing_values_and_duplicates() -> None:
    transactions = _transactions()
    transactions.loc[0, "merchant_category"] = None
    transactions.loc[0, "location_distance"] = None
    duplicated = pd.concat([transactions, transactions.iloc[[0]]], ignore_index=True)
    cleaned = clean_transactions(duplicated)
    assert len(cleaned) == 3
    assert cleaned.loc[0, "merchant_category"] == "unknown"
    assert cleaned["location_distance"].notna().all()
