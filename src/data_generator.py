"""Create reproducible, entirely synthetic UPI-like transaction data."""

import argparse
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

from config import DEFAULT_DATASET_SIZE, RANDOM_STATE, RAW_DATA_PATH

_CITIES = {
    "Mumbai": (19.0760, 72.8777),
    "Delhi": (28.6139, 77.2090),
    "Bengaluru": (12.9716, 77.5946),
    "Hyderabad": (17.3850, 78.4867),
    "Chennai": (13.0827, 80.2707),
    "Kolkata": (22.5726, 88.3639),
    "Pune": (18.5204, 73.8567),
    "Jaipur": (26.9124, 75.7873),
    "Ahmedabad": (23.0225, 72.5714),
    "Lucknow": (26.8467, 80.9462),
}


def _distance_km(
    first_latitude: np.ndarray,
    first_longitude: np.ndarray,
    second_latitude: np.ndarray,
    second_longitude: np.ndarray,
) -> np.ndarray:
    """Return vectorized great-circle distances between two coordinate arrays."""
    first_latitude = np.radians(first_latitude)
    second_latitude = np.radians(second_latitude)
    latitude_delta = second_latitude - first_latitude
    longitude_delta = np.radians(second_longitude - first_longitude)
    haversine = (
        np.sin(latitude_delta / 2) ** 2
        + np.cos(first_latitude)
        * np.cos(second_latitude)
        * np.sin(longitude_delta / 2) ** 2
    )
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(haversine, 0, 1)))


def generate_transactions(
    n_transactions: int = DEFAULT_DATASET_SIZE,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Generate labeled transactions whose fraud risk has multiple noisy causes."""
    if n_transactions < 100:
        raise ValueError("Generate at least 100 transactions.")

    rng = np.random.default_rng(random_state)
    user_count = max(100, n_transactions // 18)
    receiver_count = max(100, n_transactions // 18)
    user_indices = rng.integers(0, user_count, n_transactions)
    senders = np.array([f"user_{value:05d}" for value in user_indices])

    start = np.datetime64("2025-01-01T00:00:00")
    offsets = rng.integers(0, 90 * 24 * 60 * 60, n_transactions)
    timestamps = start + offsets.astype("timedelta64[s]")
    burst_sender_count = max(1, user_count // 20)
    burst_senders = rng.choice(user_count, size=burst_sender_count, replace=False)
    burst_anchor_by_sender = rng.integers(0, 90 * 24 * 60 * 60, user_count)
    clustered = np.isin(user_indices, burst_senders) & (rng.random(n_transactions) < 0.8)
    cluster_rows = np.flatnonzero(clustered)
    timestamps[clustered] = (
        start
        + burst_anchor_by_sender[user_indices[clustered]].astype("timedelta64[s]")
        + rng.integers(0, 3_600, len(cluster_rows)).astype("timedelta64[s]")
    )

    categories = np.array(
        [
            "groceries",
            "food",
            "shopping",
            "utilities",
            "travel",
            "peer_to_peer",
            "fuel",
            "entertainment",
        ]
    )
    category_weights = np.array([0.20, 0.18, 0.16, 0.12, 0.10, 0.13, 0.06, 0.05])
    merchant_category = rng.choice(categories, n_transactions, p=category_weights)
    category_multipliers = {
        "groceries": 0.7,
        "food": 0.45,
        "shopping": 2.1,
        "utilities": 1.0,
        "travel": 2.4,
        "peer_to_peer": 1.4,
        "fuel": 0.8,
        "entertainment": 1.2,
    }
    sender_baselines = rng.lognormal(mean=4.8, sigma=0.65, size=user_count)
    baseline = sender_baselines[user_indices]
    amount = (
        rng.lognormal(mean=0.0, sigma=0.72, size=n_transactions)
        * baseline
        * np.array([category_multipliers[value] for value in merchant_category])
    )
    amount = np.round(np.clip(amount, 10, 150_000), 2)

    sender_locations = rng.choice(list(_CITIES), n_transactions)
    receiver_locations = rng.choice(list(_CITIES), n_transactions)
    city_latitudes = np.array([_CITIES[value][0] for value in _CITIES])
    city_longitudes = np.array([_CITIES[value][1] for value in _CITIES])
    city_to_index = {city: index for index, city in enumerate(_CITIES)}
    sender_city_indices = np.array([city_to_index[value] for value in sender_locations])
    receiver_city_indices = np.array([city_to_index[value] for value in receiver_locations])
    distance = _distance_km(
        city_latitudes[sender_city_indices],
        city_longitudes[sender_city_indices],
        city_latitudes[receiver_city_indices],
        city_longitudes[receiver_city_indices],
    )
    distance = np.round(distance + rng.gamma(shape=1.5, scale=2.0, size=n_transactions), 2)

    users = np.arange(user_count)
    primary_device = {user: f"device_{user:05d}_0" for user in users}
    is_new_device = rng.random(n_transactions) < 0.035
    device_ids = np.array([primary_device[user] for user in user_indices], dtype=object)
    for row_index in np.flatnonzero(is_new_device):
        device_ids[row_index] = f"device_new_{row_index:07d}"

    preferred_receivers = rng.integers(0, receiver_count, size=(user_count, 4))
    global_receiver_choices = rng.integers(0, receiver_count, n_transactions)
    preferred_slots = rng.integers(0, preferred_receivers.shape[1], n_transactions)
    use_preferred = rng.random(n_transactions) < 0.85
    receiver_indices = np.where(
        use_preferred,
        preferred_receivers[user_indices, preferred_slots],
        global_receiver_choices,
    )
    receiver_ids = np.array([f"payee_{value:05d}" for value in receiver_indices])
    ordered_positions = np.argsort(timestamps, kind="stable")
    seen_pairs: set[tuple[str, str]] = set()
    is_new_receiver = np.zeros(n_transactions, dtype=bool)
    for row_index in ordered_positions:
        pair = (senders[row_index], receiver_ids[row_index])
        is_new_receiver[row_index] = pair not in seen_pairs
        seen_pairs.add(pair)

    hours = pd.DatetimeIndex(timestamps).hour.to_numpy()
    night = (hours <= 5) | (hours >= 23)
    high_spend = amount > np.maximum(baseline * 4.0, 5_000)
    burst_indicator = np.zeros(n_transactions, dtype=float)
    recent_by_sender: dict[str, deque[int]] = defaultdict(deque)
    timestamp_seconds = timestamps.astype("datetime64[s]").astype(np.int64)
    for row_index in ordered_positions:
        sender = senders[row_index]
        sender_events = recent_by_sender[sender]
        current_time = int(timestamp_seconds[row_index])
        while sender_events and current_time - sender_events[0] > 3_600:
            sender_events.popleft()
        burst_indicator[row_index] = len(sender_events) + 1
        sender_events.append(current_time)
    concentrated_activity = burst_indicator >= 5

    log_odds = (
        -5.1
        + 1.05 * is_new_device
        + 1.00 * is_new_receiver
        + 1.00 * night
        + 1.25 * high_spend
        + 0.65 * (distance > 700)
        + 1.15 * concentrated_activity
        + 0.45 * (merchant_category == "peer_to_peer")
        + rng.normal(0, 0.45, n_transactions)
    )
    fraud_probability = 1.0 / (1.0 + np.exp(-log_odds))
    is_fraud = (rng.random(n_transactions) < fraud_probability).astype(np.int8)

    frame = pd.DataFrame(
        {
            "transaction_id": [f"txn_{index:08d}" for index in range(n_transactions)],
            "sender_id": senders,
            "receiver_id": receiver_ids,
            "amount": amount,
            "timestamp": pd.to_datetime(timestamps, utc=True),
            "merchant_category": merchant_category,
            "upi_provider": rng.choice(
                ["Provider_A", "Provider_B", "Provider_C", "Provider_D"],
                n_transactions,
                p=[0.35, 0.30, 0.22, 0.13],
            ),
            "device_id": device_ids,
            "sender_location": sender_locations,
            "receiver_location": receiver_locations,
            "ip_address": [
                f"198.51.100.{value}" for value in rng.integers(1, 255, n_transactions)
            ],
            "location_distance": distance,
            "is_new_device": is_new_device.astype(np.int8),
            "is_new_receiver": is_new_receiver.astype(np.int8),
            "is_fraud": is_fraud,
        }
    )
    return frame.sort_values(["timestamp", "transaction_id"], kind="stable").reset_index(drop=True)


def save_dataset(
    output_path: Path = RAW_DATA_PATH,
    n_transactions: int = DEFAULT_DATASET_SIZE,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Generate and write the raw synthetic transaction CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    transactions = generate_transactions(n_transactions, random_state)
    transactions.to_csv(output_path, index=False)
    return transactions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=DEFAULT_DATASET_SIZE)
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    parser.add_argument("--output", type=Path, default=RAW_DATA_PATH)
    arguments = parser.parse_args()
    transactions = save_dataset(arguments.output, arguments.rows, arguments.seed)
    print(
        f"Saved {len(transactions):,} synthetic transactions to {arguments.output} "
        f"({transactions['is_fraud'].mean():.2%} labeled fraud)."
    )


if __name__ == "__main__":
    main()
