"""Train, compare, evaluate, and persist the fraud and anomaly models."""

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from config import (
    APPROVE_MAX_PROBABILITY,
    ANOMALY_MODEL_PATH,
    DEFAULT_DATASET_SIZE,
    MODEL_DIR,
    MODEL_PATH,
    PREPROCESSOR_PATH,
    PROCESSED_DATA_PATH,
    RANDOM_STATE,
    RAW_DATA_PATH,
    STEP_UP_MAX_PROBABILITY,
)
from src.anomaly_detection import anomaly_probabilities, fit_anomaly_detector
from src.data_generator import save_dataset
from src.evaluate import evaluate_probabilities, save_evaluation_plots, save_metrics
from src.feature_engineering import CATEGORICAL_FEATURES, FEATURE_COLUMNS, engineer_features
from src.preprocessing import build_preprocessor, clean_transactions, outlier_summary, split_features


def _build_estimator(name: str, positive_weight: float, use_smote: bool) -> Any:
    if name == "logistic_regression":
        return LogisticRegression(
            max_iter=1_000,
            class_weight=None if use_smote else "balanced",
            solver="liblinear",
            random_state=RANDOM_STATE,
        )
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=160,
            max_depth=14,
            min_samples_leaf=2,
            class_weight=None if use_smote else "balanced_subsample",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    if name == "xgboost":
        return XGBClassifier(
            n_estimators=220,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.9,
            min_child_weight=2,
            reg_lambda=2.0,
            scale_pos_weight=1.0 if use_smote else positive_weight,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    raise ValueError(f"Unsupported supervised model: {name}")


def _operational_score(metrics: dict[str, Any]) -> float:
    score = 0.60 * metrics["f2"] + 0.40 * metrics["pr_auc"]
    if metrics["precision"] < 0.10:
        score *= 0.85
    return float(score)


def train_models(
    transactions: pd.DataFrame,
    test_size: float = 0.2,
    model_names: tuple[str, ...] = ("logistic_regression", "random_forest", "xgboost"),
    use_smote: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train candidate classifiers and choose by fraud-sensitive validation metrics."""
    cleaned = clean_transactions(transactions)
    engineered = engineer_features(cleaned)
    X_train, X_test, y_train, y_test = split_features(engineered, test_size=test_size)
    positive_count = int(y_train.sum())
    negative_count = len(y_train) - positive_count
    if use_smote and positive_count < 2:
        raise ValueError("SMOTENC needs at least two fraud examples in the training split.")

    candidates: dict[str, Any] = {}
    comparison: dict[str, dict[str, Any]] = {}
    candidate_predictions: dict[str, np.ndarray] = {}
    for name in model_names:
        steps: list[tuple[str, Any]] = []
        if use_smote:
            steps.append(
                (
                    "sampler",
                    SMOTENC(
                        categorical_features=list(CATEGORICAL_FEATURES),
                        random_state=RANDOM_STATE,
                        k_neighbors=min(5, positive_count - 1),
                    ),
                )
            )
        steps.extend(
            [
                ("preprocessor", build_preprocessor()),
                ("classifier", _build_estimator(name, negative_count / positive_count, use_smote)),
            ]
        )
        pipeline = Pipeline(steps=steps)
        pipeline.fit(X_train, y_train)
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        metrics = evaluate_probabilities(
            y_test, probabilities, threshold=APPROVE_MAX_PROBABILITY
        )
        metrics["operational_score"] = _operational_score(metrics)
        candidates[name] = pipeline
        comparison[name] = metrics
        candidate_predictions[name] = probabilities

    if not candidates:
        raise ValueError("At least one supervised model must be selected for training.")
    best_name = max(comparison, key=lambda name: comparison[name]["operational_score"])
    tree_names = [name for name in ("xgboost", "random_forest") if name in candidates]
    if tree_names:
        best_tree_name = max(tree_names, key=lambda name: comparison[name]["operational_score"])
        if comparison[best_tree_name]["operational_score"] >= (
            comparison[best_name]["operational_score"] - 0.02
        ):
            best_name = best_tree_name

    best_model = candidates[best_name]
    best_matrix = best_model.named_steps["preprocessor"].transform(X_train)
    test_matrix = best_model.named_steps["preprocessor"].transform(X_test)
    shap_background = None
    if not hasattr(best_model.named_steps["classifier"], "feature_importances_"):
        background_rows = X_train.sample(
            n=min(100, len(X_train)),
            random_state=RANDOM_STATE,
        )
        shap_background = best_model.named_steps["preprocessor"].transform(background_rows)
    anomaly_detector = fit_anomaly_detector(best_matrix)
    anomaly_metrics = evaluate_probabilities(
        y_test,
        anomaly_probabilities(anomaly_detector, test_matrix),
        threshold=0.5,
    )
    anomaly_metrics["operational_score"] = _operational_score(anomaly_metrics)
    comparison["isolation_forest"] = anomaly_metrics
    bundle = {
        "model": best_model,
        "model_name": best_name,
        "feature_columns": list(FEATURE_COLUMNS),
        "validation_metrics": comparison[best_name],
        "shap_background": shap_background,
        "anomaly_detector": anomaly_detector,
        "anomaly_preprocessor": best_model.named_steps["preprocessor"],
        "selection_metric": "0.60 * F2 + 0.40 * PR-AUC at approve threshold",
        "use_smote": use_smote,
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    engineered.to_csv(PROCESSED_DATA_PATH, index=False)
    joblib.dump(bundle, MODEL_PATH)
    joblib.dump(best_model.named_steps["preprocessor"], PREPROCESSOR_PATH)
    joblib.dump(
        {
            "detector": anomaly_detector,
            "preprocessor": best_model.named_steps["preprocessor"],
        },
        ANOMALY_MODEL_PATH,
    )
    selected_probabilities = candidate_predictions[best_name]
    save_evaluation_plots(
        y_test,
        selected_probabilities,
        comparison,
        best_model,
        MODEL_DIR,
    )
    report = {
        "selected_model": best_name,
        "selection_metric": bundle["selection_metric"],
        "thresholds": {
            "approve_max_probability": APPROVE_MAX_PROBABILITY,
            "step_up_max_probability": STEP_UP_MAX_PROBABILITY,
        },
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "train_fraud_rate": float(y_train.mean()),
        "test_fraud_rate": float(y_test.mean()),
        "outlier_analysis": outlier_summary(cleaned),
        "models": comparison,
    }
    save_metrics(report, Path(MODEL_DIR / "metrics.json"))
    return bundle, report


def load_or_generate_dataset(rows: int = DEFAULT_DATASET_SIZE) -> pd.DataFrame:
    """Load the raw CSV, creating the reproducible default dataset if absent."""
    if not RAW_DATA_PATH.exists():
        return save_dataset(RAW_DATA_PATH, n_transactions=rows)
    return pd.read_csv(RAW_DATA_PATH, parse_dates=["timestamp"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=DEFAULT_DATASET_SIZE)
    parser.add_argument("--smote", action="store_true", help="Apply SMOTENC to training rows only.")
    parser.add_argument("--test-size", type=float, default=0.2)
    arguments = parser.parse_args()
    transactions = load_or_generate_dataset(arguments.rows)
    _, report = train_models(
        transactions,
        test_size=arguments.test_size,
        use_smote=arguments.smote,
    )
    print(json.dumps(report, indent=2))
    print(f"\nSaved selected model ({report['selected_model']}) to {MODEL_PATH}")


if __name__ == "__main__":
    main()
