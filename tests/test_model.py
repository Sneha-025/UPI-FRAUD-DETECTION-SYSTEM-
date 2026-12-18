import joblib
import pandas as pd

from src.data_generator import generate_transactions
from src.evaluate import evaluate_probabilities
from src.explainability import explain_transaction
from src.risk_engine import assess_risk
from src.train import train_models


def test_fraud_metrics_and_risk_levels() -> None:
    metrics = evaluate_probabilities(
        actual=[0, 0, 1, 1],
        probabilities=[0.1, 0.4, 0.6, 0.9],
        threshold=0.5,
    )
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["pr_auc"] > 0.9

    assert assess_risk(0.1, 500, False, False).risk_category == "APPROVE"
    low_value = assess_risk(0.35, 500, False, False, anomaly_score=0.2)
    assert low_value.risk_category == "APPROVE"
    assert low_value.contextual_safeguard_applied is True
    assert assess_risk(0.5, 5_000, True, True).risk_category == "STEP-UP VERIFICATION"
    assert assess_risk(0.9, 5_000, True, True).risk_category == "BLOCK / MANUAL REVIEW"


def test_logistic_training_persists_a_loadable_model(tmp_path, monkeypatch) -> None:
    import src.train as training
    from src.feature_engineering import FEATURE_COLUMNS

    monkeypatch.setattr(training, "MODEL_DIR", tmp_path / "models")
    monkeypatch.setattr(training, "MODEL_PATH", tmp_path / "models" / "fraud_model.pkl")
    monkeypatch.setattr(training, "PREPROCESSOR_PATH", tmp_path / "models" / "preprocessor.pkl")
    monkeypatch.setattr(training, "ANOMALY_MODEL_PATH", tmp_path / "models" / "anomaly_model.pkl")
    monkeypatch.setattr(
        training, "PROCESSED_DATA_PATH", tmp_path / "data" / "engineered.csv"
    )
    transactions = generate_transactions(1_500, random_state=13)
    bundle, report = train_models(
        pd.DataFrame(transactions),
        model_names=("logistic_regression",),
    )
    sample = transactions.iloc[:1].copy()
    features = training.engineer_features(training.clean_transactions(sample))
    assert len(FEATURE_COLUMNS) == bundle["model"].named_steps["preprocessor"].n_features_in_
    assert bundle["model"].predict_proba(features.loc[:, list(FEATURE_COLUMNS)]).shape == (1, 2)
    explanations = explain_transaction(
        bundle["model"],
        features.loc[:, list(FEATURE_COLUMNS)],
        background=bundle["shap_background"],
    )
    assert len(explanations) == 5
    assert {item["direction"] for item in explanations}.issubset({"increases", "decreases"})
    assert report["selected_model"] == "logistic_regression"
    assert (tmp_path / "models" / "fraud_model.pkl").exists()
    assert (tmp_path / "models" / "roc_curve.png").exists()
    persisted = joblib.load(tmp_path / "models" / "fraud_model.pkl")
    assert persisted["model_name"] == "logistic_regression"
