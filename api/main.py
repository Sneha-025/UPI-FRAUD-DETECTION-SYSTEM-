"""FastAPI application for local, simulated transaction risk scoring."""

import hashlib
import ipaddress
import json
import logging
import sqlite3
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from config import (
    APPROVE_MAX_PROBABILITY,
    MAX_BATCH_SIZE,
    MODEL_PATH,
)
from database import db
from src.anomaly_detection import anomaly_probability
from src.explainability import explain_transaction
from src.feature_engineering import FEATURE_COLUMNS, features_for_transaction
from src.risk_engine import assess_risk


class JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload)


logger = logging.getLogger("upi_fraud_api")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonLogFormatter())
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


class TransactionRequest(BaseModel):
    transaction_id: str | None = Field(default=None, min_length=1, max_length=80)
    sender_id: str = Field(min_length=1, max_length=80)
    receiver_id: str = Field(min_length=1, max_length=80)
    amount: float = Field(gt=0, le=10_000_000)
    timestamp: datetime
    merchant_category: str = Field(min_length=1, max_length=80)
    upi_provider: str = Field(min_length=1, max_length=80)
    device_id: str = Field(min_length=1, max_length=120)
    sender_location: str = Field(min_length=1, max_length=80)
    receiver_location: str = Field(min_length=1, max_length=80)
    ip_address: str = Field(min_length=3, max_length=64)
    location_distance: float = Field(ge=0, le=25_000)
    is_new_device: bool = False
    is_new_receiver: bool = False

    @field_validator("ip_address")
    @classmethod
    def validate_ip_address(cls, value: str) -> str:
        try:
            ipaddress.ip_address(value)
        except ValueError as error:
            raise ValueError("ip_address must be a valid IPv4 or IPv6 address.") from error
        return value


class BatchPredictionRequest(BaseModel):
    transactions: list[TransactionRequest] = Field(min_length=1, max_length=MAX_BATCH_SIZE)


def _load_model_bundle() -> dict[str, Any] | None:
    if not MODEL_PATH.exists():
        logger.error("Model artifact is missing; train the model before requesting predictions.")
        return None
    bundle = joblib.load(MODEL_PATH)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError(f"Model artifact at {MODEL_PATH} has an invalid format.")
    if not callable(getattr(bundle["model"], "predict_proba", None)):
        raise ValueError(f"Model artifact at {MODEL_PATH} cannot produce probabilities.")
    if bundle.get("feature_columns") != list(FEATURE_COLUMNS):
        raise ValueError(f"Model artifact at {MODEL_PATH} has incompatible input features.")
    if bundle.get("anomaly_detector") is None or bundle.get("anomaly_preprocessor") is None:
        raise ValueError(f"Model artifact at {MODEL_PATH} is missing the anomaly detector.")
    logger.info("Loaded model artifact: %s", bundle.get("model_name", "unknown"))
    return bundle


@asynccontextmanager
async def lifespan(application: FastAPI):
    db.initialize_database()
    application.state.model_bundle = _load_model_bundle()
    yield


app = FastAPI(
    title="UPI Fraud Detection Simulation API",
    description=(
        "A local demonstration API for synthetic UPI-like transaction risk scoring. "
        "It does not connect to payment rails or block real payments."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def _bundle(request: Request) -> dict[str, Any]:
    bundle = getattr(request.app.state, "model_bundle", None)
    if bundle is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is not loaded. Train it with `python -m src.train` first.",
        )
    return bundle


def _score_one(
    transaction: TransactionRequest,
    model_bundle: dict[str, Any],
    additional_history: pd.DataFrame | None = None,
) -> dict[str, Any]:
    row = transaction.model_dump() if hasattr(transaction, "model_dump") else transaction.dict()
    parsed_timestamp = pd.Timestamp(row["timestamp"])
    if parsed_timestamp.tzinfo is None:
        parsed_timestamp = parsed_timestamp.tz_localize("UTC")
    row["timestamp"] = parsed_timestamp.tz_convert("UTC").isoformat()
    if row["transaction_id"] is None:
        fingerprint = json.dumps(row, sort_keys=True, separators=(",", ":"), default=str)
        row["transaction_id"] = f"sim_{hashlib.sha256(fingerprint.encode()).hexdigest()[:32]}"
    row["is_new_device"] = int(row["is_new_device"])
    row["is_new_receiver"] = int(row["is_new_receiver"])

    if db.transaction_exists(row["transaction_id"]):
        raise HTTPException(status_code=409, detail="transaction_id has already been processed.")

    history = pd.DataFrame(db.get_sender_history(row["sender_id"], row["timestamp"]))
    if additional_history is not None and not additional_history.empty:
        history = pd.concat([history, additional_history], ignore_index=True, sort=False)
    features = features_for_transaction(row, history)
    model = model_bundle["model"]
    probabilities = np.asarray(
        model.predict_proba(features.loc[:, list(FEATURE_COLUMNS)]),
        dtype=float,
    )
    if probabilities.shape != (1, 2):
        raise ValueError(f"Model returned invalid probability shape: {probabilities.shape}.")
    probability = float(probabilities[0, 1])
    detector = model_bundle["anomaly_detector"]
    anomaly_preprocessor = model_bundle["anomaly_preprocessor"]
    anomaly_matrix = anomaly_preprocessor.transform(features.loc[:, list(FEATURE_COLUMNS)])
    anomaly_score = anomaly_probability(detector, anomaly_matrix)

    decision = assess_risk(
        probability,
        float(row["amount"]),
        bool(row["is_new_device"]),
        bool(row["is_new_receiver"]),
        anomaly_score,
    )
    explanation = explain_transaction(
        model,
        features,
        background=model_bundle.get("shap_background"),
    )
    return {
        "transaction": row,
        "fraud_probability": probability,
        "risk_category": decision.risk_category,
        "recommended_action": decision.recommended_action,
        "anomaly_score": anomaly_score,
        "contextual_safeguard_applied": decision.contextual_safeguard_applied,
        "explanation": explanation,
        "explanation_caveat": "Model explanations are indicators, not proof of fraud.",
    }


@app.get("/health")
def health(request: Request) -> dict[str, Any]:
    loaded = getattr(request.app.state, "model_bundle", None) is not None
    return {
        "status": "ok" if loaded else "degraded",
        "model_loaded": loaded,
        "simulation_only": True,
    }


@app.post("/predict")
def predict(transaction: TransactionRequest, request: Request) -> dict[str, Any]:
    prediction = _score_one(transaction, _bundle(request))
    try:
        db.save_predictions([prediction])
    except sqlite3.IntegrityError as error:
        logger.exception("Could not persist prediction transaction_id=%s", prediction["transaction"]["transaction_id"])
        if "UNIQUE constraint failed" in str(error):
            raise HTTPException(status_code=409, detail="transaction_id has already been processed.") from error
        raise
    except sqlite3.Error as error:
        logger.exception("Database error while persisting prediction")
        raise HTTPException(status_code=500, detail="Could not persist transaction prediction.") from error
    logger.info(
        "Prediction completed transaction_id=%s risk=%s",
        prediction["transaction"]["transaction_id"],
        prediction["risk_category"],
    )
    return prediction


@app.post("/predict/batch")
def predict_batch(batch: BatchPredictionRequest, request: Request) -> dict[str, Any]:
    model_bundle = _bundle(request)
    transaction_ids = [
        transaction.transaction_id
        for transaction in batch.transactions
        if transaction.transaction_id is not None
    ]
    if len(transaction_ids) != len(set(transaction_ids)):
        raise HTTPException(status_code=409, detail="Duplicate transaction_id in request batch.")
    ordered_transactions = sorted(
        enumerate(batch.transactions),
        key=lambda item: (
            item[1].timestamp.replace(tzinfo=timezone.utc)
            if item[1].timestamp.tzinfo is None
            else item[1].timestamp.astimezone(timezone.utc)
        ),
    )
    batch_history: dict[str, list[dict[str, Any]]] = {}
    predictions_by_index: dict[int, dict[str, Any]] = {}
    for original_index, transaction in ordered_transactions:
        sender_history = pd.DataFrame(batch_history.get(transaction.sender_id, []))
        prediction = _score_one(transaction, model_bundle, sender_history)
        predictions_by_index[original_index] = prediction
        history_row = dict(prediction["transaction"])
        history_row["is_fraud"] = 0
        batch_history.setdefault(transaction.sender_id, []).append(history_row)
    predictions = [predictions_by_index[index] for index in range(len(batch.transactions))]
    try:
        db.save_predictions(predictions)
    except sqlite3.IntegrityError as error:
        logger.exception("Could not persist a batch of %s predictions", len(predictions))
        if "UNIQUE constraint failed" in str(error):
            raise HTTPException(status_code=409, detail="A transaction_id has already been processed.") from error
        raise
    except sqlite3.Error as error:
        logger.exception("Database error while persisting prediction batch")
        raise HTTPException(status_code=500, detail="Could not persist prediction batch.") from error
    return {"count": len(predictions), "predictions": predictions}


@app.get("/stats")
def stats(request: Request) -> dict[str, Any]:
    statistics = db.get_statistics()
    bundle = getattr(request.app.state, "model_bundle", None)
    if bundle is not None:
        validation_metrics = bundle.get("validation_metrics", {})
        statistics["fraud_detection_rate"] = validation_metrics.get("recall")
    return statistics


@app.get("/transactions")
def transactions(limit: int = Query(default=100, ge=1, le=1_000)) -> list[dict[str, Any]]:
    return db.list_transactions(limit)


@app.get("/alerts")
def alerts(limit: int = Query(default=100, ge=1, le=1_000)) -> list[dict[str, Any]]:
    return db.list_alerts(limit, probability_threshold=APPROVE_MAX_PROBABILITY)


@app.exception_handler(Exception)
async def unexpected_error_handler(request: Request, error: Exception) -> JSONResponse:
    logger.exception("Unhandled request error path=%s", request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected server error occurred."},
    )
