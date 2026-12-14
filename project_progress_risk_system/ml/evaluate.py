"""Evaluation metrics, PR-AUC, calibration Brier score, and validation threshold selection."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    fbeta_score,
    mean_absolute_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)


def evaluate_regression_model(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, and R² Score."""
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def select_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    beta: float = 1.5,
) -> float:
    """Select decision threshold on validation data prioritizing delay recall via F-beta score."""
    best_thresh = 0.50
    best_score = -1.0
    for t in np.linspace(0.25, 0.70, 46):
        preds = (y_prob >= t).astype(int)
        score = fbeta_score(y_true, preds, beta=beta, zero_division=0)
        if score > best_score:
            best_score = score
            best_thresh = float(t)
    return round(best_thresh, 2)


def evaluate_classification_model(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> Dict[str, Any]:
    """Compute Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, Brier calibration, and curves."""
    y_pred = (y_prob >= threshold).astype(int)

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    if len(fpr) > 60:
        idx = np.linspace(0, len(fpr) - 1, 60, dtype=int)
        fpr, tpr = fpr[idx], tpr[idx]

    prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_prob)
    if len(prec_curve) > 60:
        idx = np.linspace(0, len(prec_curve) - 1, 60, dtype=int)
        prec_curve, rec_curve = prec_curve[idx], rec_curve[idx]

    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=8, strategy="quantile")

    return {
        "threshold": round(float(threshold), 3),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "roc_curve": {
            "fpr": [round(float(x), 4) for x in fpr],
            "tpr": [round(float(x), 4) for x in tpr],
        },
        "pr_curve": {
            "precision": [round(float(x), 4) for x in prec_curve],
            "recall": [round(float(x), 4) for x in rec_curve],
        },
        "calibration_curve": {
            "prob_true": [round(float(x), 4) for x in prob_true],
            "prob_pred": [round(float(x), 4) for x in prob_pred],
        },
    }


def extract_feature_importance(model: Any, feature_names: List[str], top_n: int = 18) -> Dict[str, float]:
    """Extract normalized feature importances or absolute linear coefficients."""
    # Unwrap CalibratedClassifierCV if present
    base = model
    if hasattr(model, "calibrated_classifiers_") and model.calibrated_classifiers_:
        base = model.calibrated_classifiers_[0].estimator

    importances: np.ndarray | None = None
    if hasattr(base, "feature_importances_"):
        importances = np.asarray(base.feature_importances_, dtype=float)
    elif hasattr(base, "coef_"):
        coef = np.asarray(base.coef_, dtype=float)
        importances = np.abs(coef[0] if coef.ndim > 1 else coef)

    if importances is None or len(importances) != len(feature_names):
        return {}

    total = float(importances.sum())
    if total > 0:
        importances = importances / total

    pairs = sorted(zip(feature_names, importances), key=lambda kv: kv[1], reverse=True)[:top_n]
    return {name: round(float(val), 4) for name, val in pairs}
