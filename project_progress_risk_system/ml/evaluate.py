"""Evaluation metric calculators for regression and classification ML models."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)


def evaluate_regression_model(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, and R² Score for regression models."""
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def evaluate_classification_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> Dict[str, Any]:
    """Compute classification metrics, confusion matrix, and ROC curve points."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    # Subsample ROC curve to max 60 points for compact JSON serialization
    if len(fpr) > 60:
        idx = np.linspace(0, len(fpr) - 1, 60, dtype=int)
        fpr = fpr[idx]
        tpr = tpr[idx]

    cm = confusion_matrix(y_true, y_pred).tolist()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": cm,
        "roc_curve": {
            "fpr": [round(float(x), 4) for x in fpr],
            "tpr": [round(float(x), 4) for x in tpr],
        },
    }


def extract_feature_importance(model: Any, feature_names: List[str], top_n: int = 15) -> Dict[str, float]:
    """Extract normalized feature importances or absolute coefficients from a trained estimator."""
    importances: np.ndarray | None = None
    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        importances = np.abs(coef[0] if coef.ndim > 1 else coef)

    if importances is None or len(importances) != len(feature_names):
        return {}

    total = float(importances.sum())
    if total > 0:
        importances = importances / total

    pairs = sorted(zip(feature_names, importances), key=lambda kv: kv[1], reverse=True)[:top_n]
    return {name: round(float(val), 4) for name, val in pairs}
