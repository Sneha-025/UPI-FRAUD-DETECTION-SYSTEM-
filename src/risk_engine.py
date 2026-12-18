"""Configurable simulation-only transaction risk decisions."""

from dataclasses import dataclass

from config import (
    APPROVE_MAX_PROBABILITY,
    LOW_VALUE_AMOUNT,
    STEP_UP_MAX_PROBABILITY,
)


@dataclass(frozen=True)
class RiskDecision:
    probability: float
    risk_category: str
    recommended_action: str
    contextual_safeguard_applied: bool


def assess_risk(
    probability: float,
    amount: float,
    is_new_device: bool,
    is_new_receiver: bool,
    anomaly_score: float = 0.0,
) -> RiskDecision:
    """Map calibrated risk to a simulation response with a low-value safeguard."""
    if not 0.0 <= probability <= 1.0:
        raise ValueError("Fraud probability must be between 0 and 1.")
    if amount <= 0:
        raise ValueError("Transaction amount must be positive.")
    if not 0.0 <= anomaly_score <= 1.0:
        raise ValueError("Anomaly score must be between 0 and 1.")

    ordinary_low_value = (
        amount <= LOW_VALUE_AMOUNT
        and not is_new_device
        and not is_new_receiver
        and anomaly_score < 0.65
        and probability >= APPROVE_MAX_PROBABILITY
        and probability < min(STEP_UP_MAX_PROBABILITY, APPROVE_MAX_PROBABILITY + 0.10)
    )
    if ordinary_low_value or probability < APPROVE_MAX_PROBABILITY:
        category, action = "APPROVE", "Allow simulated transaction"
    elif probability < STEP_UP_MAX_PROBABILITY:
        category, action = "STEP-UP VERIFICATION", "Request additional verification"
    else:
        category, action = "BLOCK / MANUAL REVIEW", "Hold for simulated manual review"

    return RiskDecision(
        probability=probability,
        risk_category=category,
        recommended_action=action,
        contextual_safeguard_applied=ordinary_low_value,
    )
