"""SQLite storage helpers; the schema can be migrated to PostgreSQL easily."""

import csv
import json
import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from config import APPROVE_MAX_PROBABILITY, DATABASE_PATH, RAW_DATA_PATH

logger = logging.getLogger(__name__)
_RAW_COLUMNS = (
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
)


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH, timeout=15)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_database() -> None:
    """Create the transaction schema and load the raw CSV once, if available."""
    with _connect() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS transactions (
                transaction_id TEXT PRIMARY KEY,
                sender_id TEXT NOT NULL,
                receiver_id TEXT NOT NULL,
                amount REAL NOT NULL CHECK (amount > 0),
                timestamp TEXT NOT NULL,
                merchant_category TEXT NOT NULL,
                upi_provider TEXT NOT NULL,
                device_id TEXT NOT NULL,
                sender_location TEXT NOT NULL,
                receiver_location TEXT NOT NULL,
                ip_address TEXT NOT NULL,
                location_distance REAL NOT NULL,
                is_new_device INTEGER NOT NULL,
                is_new_receiver INTEGER NOT NULL,
                is_fraud INTEGER,
                risk_probability REAL,
                risk_category TEXT,
                recommended_action TEXT,
                anomaly_score REAL,
                explanation TEXT
            )
            """
        )
        count = connection.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
        if count == 0 and RAW_DATA_PATH.exists():
            seed_transactions_from_csv(connection, RAW_DATA_PATH)
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_transactions_sender_timestamp
            ON transactions (sender_id, timestamp)
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_transactions_timestamp ON transactions (timestamp)"
        )


def seed_transactions_from_csv(
    connection: sqlite3.Connection,
    csv_path: Path = RAW_DATA_PATH,
) -> int:
    """Insert synthetic ground-truth rows into an empty database."""
    with csv_path.open("r", encoding="utf-8", newline="") as source:
        rows = csv.DictReader(source)
        placeholders = ",".join("?" for _ in range(len(_RAW_COLUMNS) + 1))
        column_names = ",".join(_RAW_COLUMNS + ("is_fraud",))
        inserted = 0
        for row in rows:
            values = [row[column] for column in _RAW_COLUMNS]
            values[3] = float(values[3])
            values[4] = datetime.fromisoformat(
                values[4].replace("Z", "+00:00")
            ).isoformat()
            values[11] = float(values[11])
            values[12] = int(values[12])
            values[13] = int(values[13])
            values.append(int(row["is_fraud"]))
            connection.execute(
                f"INSERT OR IGNORE INTO transactions ({column_names}) VALUES ({placeholders})",
                values,
            )
            inserted += 1
    logger.info("Seeded %s synthetic transactions from %s", inserted, csv_path)
    return inserted


def transaction_exists(transaction_id: str) -> bool:
    with _connect() as connection:
        result = connection.execute(
            "SELECT 1 FROM transactions WHERE transaction_id = ?", (transaction_id,)
        ).fetchone()
    return result is not None


def get_sender_history(sender_id: str, before_timestamp: str, limit: int = 10_000) -> list[dict[str, Any]]:
    """Read prior raw transactions only; no labels are used by feature engineering."""
    with _connect() as connection:
        rows = connection.execute(
            f"""
            SELECT {",".join(_RAW_COLUMNS)}, is_fraud
            FROM transactions
            WHERE sender_id = ? AND timestamp < ?
            ORDER BY timestamp DESC
            LIMIT ?
            """,
            (sender_id, before_timestamp, limit),
        ).fetchall()
    return [dict(row) for row in reversed(rows)]


def save_predictions(predictions: list[dict[str, Any]]) -> None:
    """Persist a prediction batch atomically; duplicate IDs raise IntegrityError."""
    columns = _RAW_COLUMNS + (
        "is_fraud",
        "risk_probability",
        "risk_category",
        "recommended_action",
        "anomaly_score",
        "explanation",
    )
    placeholders = ",".join("?" for _ in columns)
    sql = f"INSERT INTO transactions ({','.join(columns)}) VALUES ({placeholders})"
    with _connect() as connection:
        for prediction in predictions:
            raw = prediction["transaction"]
            values = [raw.get(column) for column in _RAW_COLUMNS]
            values[3] = float(values[3])
            values[11] = float(values[11])
            values[12] = int(values[12])
            values[13] = int(values[13])
            values.extend(
                [
                    None,
                    float(prediction["fraud_probability"]),
                    prediction["risk_category"],
                    prediction["recommended_action"],
                    float(prediction["anomaly_score"]),
                    json.dumps(prediction["explanation"]),
                ]
            )
            connection.execute(sql, values)


def _decode_row(row: sqlite3.Row) -> dict[str, Any]:
    result = dict(row)
    if result.get("explanation"):
        result["explanation"] = json.loads(result["explanation"])
    return result


def list_transactions(limit: int = 100) -> list[dict[str, Any]]:
    with _connect() as connection:
        rows = connection.execute(
            "SELECT * FROM transactions ORDER BY timestamp DESC, transaction_id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [_decode_row(row) for row in rows]


def list_alerts(limit: int = 100, probability_threshold: float = 0.30) -> list[dict[str, Any]]:
    with _connect() as connection:
        rows = connection.execute(
            """
            SELECT * FROM transactions
            WHERE (risk_probability IS NOT NULL AND risk_probability >= ?)
               OR is_fraud = 1
            ORDER BY COALESCE(risk_probability, CAST(is_fraud AS REAL)) DESC,
                     timestamp DESC
            LIMIT ?
            """,
            (probability_threshold, limit),
        ).fetchall()
    return [_decode_row(row) for row in rows]


def get_statistics() -> dict[str, Any]:
    """Return dashboard aggregates without confusing labels with model predictions."""
    with _connect() as connection:
        summary = connection.execute(
            """
            SELECT
                COUNT(*) AS total_transactions,
                SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) AS fraudulent_transactions,
                SUM(
                    CASE WHEN is_fraud = 1 OR risk_probability >= ?
                         THEN amount ELSE 0 END
                ) AS suspicious_amount,
                AVG(risk_probability) AS average_risk_score
            FROM transactions
            """,
            (APPROVE_MAX_PROBABILITY,),
        ).fetchone()
        by_category = connection.execute(
            """
            SELECT merchant_category AS category,
                   SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_count,
                   COUNT(*) AS transaction_count
            FROM transactions GROUP BY merchant_category ORDER BY fraud_count DESC
            """
        ).fetchall()
        by_provider = connection.execute(
            """
            SELECT upi_provider AS provider,
                   SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_count,
                   COUNT(*) AS transaction_count
            FROM transactions GROUP BY upi_provider ORDER BY fraud_count DESC
            """
        ).fetchall()
        trends = connection.execute(
            """
            SELECT substr(timestamp, 1, 10) AS date,
                   SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_count,
                   COUNT(*) AS transaction_count
            FROM transactions GROUP BY substr(timestamp, 1, 10) ORDER BY date
            """
        ).fetchall()
        amounts = connection.execute(
            """
            SELECT CASE
                     WHEN amount < 500 THEN '< ₹500'
                     WHEN amount < 2000 THEN '₹500–₹1,999'
                     WHEN amount < 10000 THEN '₹2,000–₹9,999'
                     ELSE '₹10,000+'
                   END AS amount_band,
                   COUNT(*) AS transaction_count,
                   SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_count
            FROM transactions GROUP BY amount_band ORDER BY MIN(amount)
            """
        ).fetchall()
        predicted_count = connection.execute(
            "SELECT COUNT(*) FROM transactions WHERE risk_probability IS NOT NULL"
        ).fetchone()[0]

    total = int(summary["total_transactions"] or 0)
    fraud_count = int(summary["fraudulent_transactions"] or 0)
    return {
        "total_transactions": total,
        "fraudulent_transactions": fraud_count,
        "fraud_prevalence": fraud_count / total if total else 0.0,
        "fraud_detection_rate": None,
        "total_suspicious_transaction_amount": float(summary["suspicious_amount"] or 0),
        "average_risk_score": (
            float(summary["average_risk_score"])
            if summary["average_risk_score"] is not None
            else None
        ),
        "predicted_transactions": int(predicted_count),
        "fraud_by_category": [dict(row) for row in by_category],
        "fraud_by_provider": [dict(row) for row in by_provider],
        "fraud_trends": [dict(row) for row in trends],
        "amount_distribution": [dict(row) for row in amounts],
    }
