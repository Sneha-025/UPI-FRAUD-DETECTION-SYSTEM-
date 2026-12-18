"""Isolation Forest helpers for a separate, unsupervised anomaly signal."""

import numpy as np
from sklearn.ensemble import IsolationForest

from config import RANDOM_STATE


def fit_anomaly_detector(training_matrix: object) -> IsolationForest:
    """Fit an Isolation Forest only on the training partition."""
    detector = IsolationForest(
        n_estimators=150,
        contamination=0.03,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    detector.fit(training_matrix)
    return detector


def anomaly_probability(detector: IsolationForest, matrix: object) -> float:
    """Convert Isolation Forest decision margins to an intuitive 0..1 risk signal."""
    return float(anomaly_probabilities(detector, matrix)[0])


def anomaly_probabilities(detector: IsolationForest, matrix: object) -> np.ndarray:
    """Return vectorized anomaly scores where higher values indicate more anomalous rows."""
    margins = np.asarray(detector.decision_function(matrix), dtype=float)
    return 1.0 / (1.0 + np.exp(np.clip(margins * 5.0, -20.0, 20.0)))
