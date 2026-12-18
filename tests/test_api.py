from fastapi.testclient import TestClient

from api import main
from database import db


class _FixedModel:
    def __init__(self):
        self.feature_rows = []

    def predict_proba(self, features):
        self.feature_rows.extend(features.to_dict(orient="records"))
        return [[0.8, 0.2] for _ in range(len(features))]


class _FixedAnomalyPreprocessor:
    def transform(self, features):
        return [[0.0] for _ in range(len(features))]


class _FixedAnomalyDetector:
    def decision_function(self, matrix):
        return [1.0 for _ in matrix]


def _payload() -> dict:
    return {
        "transaction_id": "api-test-transaction",
        "sender_id": "api-test-sender",
        "receiver_id": "api-test-payee",
        "amount": 500,
        "timestamp": "2025-07-01T12:00:00Z",
        "merchant_category": "groceries",
        "upi_provider": "Provider_A",
        "device_id": "api-test-device",
        "sender_location": "Mumbai",
        "receiver_location": "Mumbai",
        "ip_address": "198.51.100.10",
        "location_distance": 1,
        "is_new_device": False,
        "is_new_receiver": False,
    }


def test_api_health_validation_prediction_and_deduplication(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(db, "DATABASE_PATH", tmp_path / "test.db")
    monkeypatch.setattr(db, "RAW_DATA_PATH", tmp_path / "missing.csv")
    monkeypatch.setattr(main, "MODEL_PATH", tmp_path / "missing-model.pkl")
    monkeypatch.setattr(
        main,
        "explain_transaction",
        lambda model, features, background=None: [
            {
                "feature": "Transaction amount",
                "direction": "decreases",
                "contribution": -0.2,
                "explanation": "Transaction amount decreases the model-estimated risk.",
            }
        ],
    )

    with TestClient(main.app) as client:
        model = _FixedModel()
        main.app.state.model_bundle = {
            "model": model,
            "anomaly_detector": _FixedAnomalyDetector(),
            "anomaly_preprocessor": _FixedAnomalyPreprocessor(),
        }
        assert client.get("/health").json()["model_loaded"] is True
        assert client.get("/stats").json()["total_transactions"] == 0
        assert client.post("/predict", json={**_payload(), "amount": -1}).status_code == 422

        response = client.post("/predict", json=_payload())
        assert response.status_code == 200
        assert response.json()["fraud_probability"] == 0.2
        assert response.json()["risk_category"] == "APPROVE"
        assert "not proof of fraud" in response.json()["explanation_caveat"]
        assert client.post("/predict", json=_payload()).status_code == 409
        early = _payload()
        early.update(
            transaction_id="batch-early",
            sender_id="batch-sender",
            timestamp="2025-07-02T12:00:00Z",
        )
        late = _payload()
        late.update(
            transaction_id="batch-late",
            sender_id="batch-sender",
            timestamp="2025-07-02T12:30:00Z",
        )
        batch_response = client.post(
            "/predict/batch", json={"transactions": [late, early]}
        )
        assert batch_response.status_code == 200
        assert batch_response.json()["count"] == 2
        assert model.feature_rows[-1]["transaction_count_last_1h"] == 1
        recent_ids = {
            row["transaction_id"] for row in client.get("/transactions?limit=10").json()
        }
        assert "api-test-transaction" in recent_ids
