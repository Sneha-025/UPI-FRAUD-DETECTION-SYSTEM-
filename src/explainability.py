"""SHAP-based, human-readable local explanations for supervised predictions."""

import re
from typing import Any

import numpy as np
import pandas as pd


_DESCRIPTIONS = {
    "amount": "Transaction amount",
    "location_distance": "Sender-to-recipient location distance",
    "is_new_device": "Unfamiliar device indicator",
    "is_new_receiver": "First-time recipient indicator",
    "transaction_count_last_1h": "Transactions in the previous hour",
    "transaction_count_last_24h": "Transactions in the previous 24 hours",
    "avg_transaction_amount_user": "Average historical transaction amount",
    "median_transaction_amount_user": "Median historical transaction amount",
    "amount_to_median_ratio": "Amount relative to historical median spending",
    "weekend_indicator": "Weekend transaction indicator",
    "night_transaction_indicator": "Late-night transaction indicator",
    "new_receiver_indicator": "First-time recipient indicator",
    "new_device_indicator": "Unfamiliar device indicator",
    "previous_location_distance": "Distance from the previous transaction location",
    "unusual_spending_indicator": "Unusual spending indicator",
    "user_transaction_frequency": "User transaction frequency",
}


def _humanize_feature(feature_name: str) -> str:
    cleaned = re.sub(r"^(numeric|categorical)__", "", feature_name)
    for feature, description in _DESCRIPTIONS.items():
        if cleaned == feature:
            return description
        if cleaned.startswith(f"{feature}_"):
            return f"{description}: {cleaned[len(feature) + 1:]}"
    return cleaned.replace("_", " ").capitalize()


def _positive_class_shap_values(values: Any) -> np.ndarray:
    if isinstance(values, list):
        if len(values) < 2:
            raise ValueError("SHAP output did not include a positive-class explanation.")
        values = values[1]
    array = np.asarray(values)
    if array.ndim == 3:
        if array.shape[0] == 1:
            array = array[0]
        if array.ndim == 2 and array.shape[-1] == 2:
            array = array[:, 1]
        elif array.ndim == 2 and array.shape[-1] == 1:
            array = array[:, 0]
    if array.ndim == 2:
        if array.shape[0] != 1:
            raise ValueError("Expected SHAP values for exactly one transaction.")
        array = array[0]
    if array.ndim != 1:
        raise ValueError(f"Unsupported SHAP output shape: {array.shape}.")
    return array


def _explanation_text(feature: str, value: Any, direction: str) -> str:
    if "historical median spending" in feature and float(value) >= 3:
        return "Transaction amount is unusually high compared with historical spending."
    if "First-time recipient" in feature and direction == "increases":
        return "Recipient has not appeared in the sender's previous transaction history."
    if "Unfamiliar device" in feature and direction == "increases":
        return "Transaction is associated with a device not previously recognized for this sender."
    if "previous hour" in feature.lower() or "transaction frequency" in feature.lower():
        return f"{feature} {direction} the model-estimated risk."
    return f"{feature} {direction} the model-estimated risk."


def explain_transaction(
    model: Any,
    features: pd.DataFrame,
    top_n: int = 5,
    background: Any = None,
) -> list[dict[str, Any]]:
    """Explain one model score with top signed SHAP contributions."""
    if len(features) != 1:
        raise ValueError("Explainability expects exactly one transaction feature row.")
    import shap

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    transformed = preprocessor.transform(features)
    if hasattr(classifier, "feature_importances_"):
        explainer = shap.TreeExplainer(classifier)
    else:
        if background is None:
            raise ValueError("A background sample is required to explain a linear model.")
        explainer = shap.LinearExplainer(classifier, background)
    shap_output = explainer.shap_values(transformed)
    contributions = _positive_class_shap_values(shap_output)
    feature_names = preprocessor.get_feature_names_out()
    if len(feature_names) != len(contributions):
        raise ValueError("SHAP contributions do not match the transformed feature names.")

    order = np.argsort(np.abs(contributions))[::-1][:top_n]
    explanations: list[dict[str, Any]] = []
    for index in order:
        contribution = float(contributions[index])
        feature_name = str(feature_names[index])
        feature = _humanize_feature(feature_name)
        direction = "increases" if contribution >= 0 else "decreases"
        raw_name = feature_name.split("__", maxsplit=1)[-1]
        if raw_name in features.columns:
            feature_value = features.iloc[0][raw_name]
        else:
            feature_value = transformed[0, index]
        if hasattr(feature_value, "item"):
            feature_value = feature_value.item()
        explanations.append(
            {
                "feature": feature,
                "direction": direction,
                "contribution": contribution,
                "value": str(feature_value),
                "explanation": _explanation_text(feature, feature_value, direction),
            }
        )
    return explanations
