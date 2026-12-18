"""Model metrics and plots for the held-out evaluation partition."""

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def evaluate_probabilities(
    actual: Any,
    probabilities: Any,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Calculate fraud-sensitive metrics and the confusion matrix."""
    actual_values = np.asarray(actual, dtype=int)
    probability_values = np.asarray(probabilities, dtype=float)
    if len(actual_values) != len(probability_values):
        raise ValueError("Actual labels and predicted probabilities must have equal lengths.")
    if not np.isfinite(probability_values).all() or (
        (probability_values < 0) | (probability_values > 1)
    ).any():
        raise ValueError("Predicted probabilities must be finite values between 0 and 1.")
    predictions = probability_values >= threshold
    matrix = confusion_matrix(actual_values, predictions, labels=[0, 1])
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(actual_values, predictions, zero_division=0)),
        "recall": float(recall_score(actual_values, predictions, zero_division=0)),
        "f1": float(f1_score(actual_values, predictions, zero_division=0)),
        "f2": float(fbeta_score(actual_values, predictions, beta=2, zero_division=0)),
        "roc_auc": float(roc_auc_score(actual_values, probability_values)),
        "pr_auc": float(average_precision_score(actual_values, probability_values)),
        "confusion_matrix": matrix.tolist(),
    }


def save_evaluation_plots(
    actual: Any,
    probabilities: Any,
    comparison: dict[str, dict[str, float]],
    model: Any,
    output_dir: Path,
) -> None:
    """Write ROC, PR, model-comparison, and feature-importance figures."""
    output_dir.mkdir(parents=True, exist_ok=True)
    actual_values = np.asarray(actual, dtype=int)
    probability_values = np.asarray(probabilities, dtype=float)

    false_positive_rate, true_positive_rate, _ = roc_curve(actual_values, probability_values)
    plt.figure(figsize=(7, 5))
    plt.plot(false_positive_rate, true_positive_rate, label="Selected model")
    plt.plot([0, 1], [0, 1], "--", color="#888888")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve.png", dpi=150)
    plt.close()

    precision, recall, _ = precision_recall_curve(actual_values, probability_values)
    plt.figure(figsize=(7, 5))
    plt.plot(recall, precision, color="#e67e22")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-recall curve")
    plt.tight_layout()
    plt.savefig(output_dir / "precision_recall_curve.png", dpi=150)
    plt.close()

    names = list(comparison)
    plt.figure(figsize=(8, 5))
    plt.bar(names, [comparison[name]["pr_auc"] for name in names], color="#2463a6")
    plt.ylabel("PR-AUC")
    plt.title("Model comparison (PR-AUC)")
    plt.tight_layout()
    plt.savefig(output_dir / "model_comparison.png", dpi=150)
    plt.close()

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    if hasattr(classifier, "feature_importances_"):
        importance = np.asarray(classifier.feature_importances_)
    elif hasattr(classifier, "coef_"):
        importance = np.abs(np.asarray(classifier.coef_)[0])
    else:
        importance = np.zeros(len(preprocessor.get_feature_names_out()))
    feature_names = preprocessor.get_feature_names_out()
    top_indices = np.argsort(importance)[-20:]
    plt.figure(figsize=(9, 7))
    plt.barh(feature_names[top_indices], importance[top_indices], color="#158f81")
    plt.xlabel("Importance (absolute coefficient for linear models)")
    plt.title("Top model features")
    plt.tight_layout()
    plt.savefig(output_dir / "feature_importance.png", dpi=150)
    plt.close()


def save_metrics(metrics: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
