"""Unified risk analysis engine separating ML delay probability + SHAP from rule-based 5D scoring."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import shap

from ml.predict import load_risk_artifacts, predict_project_delay_risk
from risk_analysis.recommendations import generate_recommendations
from risk_analysis.risk_scoring import compute_overall_risk_score, compute_risk_indicators


FEATURE_DISPLAY_NAMES = {
    "overdue_task_ratio": "Overdue / Stale Task Ratio",
    "overdue_tasks": "Overdue Tasks Count",
    "schedule_deviation": "Schedule Deviation",
    "task_completion_rate": "Task Completion Rate",
    "started_share": "Active In-Progress Share",
    "in_review_ratio": "In-Review Work Share",
    "carried_in_ratio": "Carried-In Work Share",
    "bug_ratio": "Defect / Bug Ratio",
    "resource_utilization": "Resource Utilization",
    "deadline_proximity": "Deadline Proximity",
    "historical_completion_rate": "Historical Completion Rate",
    "board_prior_sprints": "Prior Completed Cycles",
    "remaining_duration": "Remaining Duration (Days)",
    "elapsed_duration": "Elapsed Duration (Days)",
    "planned_duration": "Planned Duration (Days)",
    "time_elapsed_ratio": "Elapsed Time Ratio",
    "pending_tasks": "Pending Tasks Count",
    "completed_tasks": "Completed Tasks Count",
    "total_tasks": "Total Tasks Count",
}


def _humanize_feature(raw_name: str) -> str:
    return FEATURE_DISPLAY_NAMES.get(raw_name, raw_name.replace("_", " ").title())


def _compute_shap_contributions(
    model: Any,
    transformed_vector: np.ndarray,
    feature_names: List[str],
    engineered_features: Dict[str, Any],
    top_n: int = 8,
) -> List[Dict[str, Any]]:
    """Compute per-feature SHAP contributions for the trained delay classifier."""
    shap_vals: np.ndarray | None = None

    try:
        base_model = model
        if hasattr(model, "calibrated_classifiers_") and model.calibrated_classifiers_:
            base_model = model.calibrated_classifiers_[0].estimator
        model_name = type(base_model).__name__
        if "LogisticRegression" in model_name:
            coef = np.asarray(base_model.coef_[0], dtype=float)
            shap_vals = coef * transformed_vector[0]
        elif any(k in model_name for k in ("XGB", "RandomForest", "LGBM", "GradientBoosting")):
            explainer = shap.TreeExplainer(base_model)
            sv = explainer.shap_values(transformed_vector)
            if isinstance(sv, list):
                sv = sv[1] if len(sv) > 1 else sv[0]
            arr = np.asarray(sv, dtype=float)
            if arr.ndim == 3:
                arr = arr[:, :, 1]
            shap_vals = arr[0]
    except Exception:
        shap_vals = None

    if shap_vals is None and hasattr(model, "coef_"):
        coef = np.asarray(model.coef_[0], dtype=float)
        shap_vals = coef * transformed_vector[0]

    if shap_vals is None or len(shap_vals) != len(feature_names):
        return []

    factors: List[Dict[str, Any]] = []
    for fname, impact in zip(feature_names, shap_vals):
        raw_val = engineered_features.get(fname)
        clean_val = round(float(raw_val), 3) if isinstance(raw_val, (int, float)) and raw_val == raw_val else None
        factors.append(
            {
                "feature": fname,
                "label": _humanize_feature(fname),
                "impact": round(float(impact), 4),
                "direction": "Increases Risk" if float(impact) > 0 else "Reduces Risk",
                "value": clean_val,
            }
        )

    factors.sort(key=lambda item: abs(item["impact"]), reverse=True)
    return factors[:top_n]


def _build_explanation_summary(
    delay_probability: float,
    risk_category: str,
    overall_score: float,
    contributing_factors: List[Dict[str, Any]],
    risk_indicators: Dict[str, Dict[str, Any]],
    model_type: str,
) -> str:
    """Synthesize a clear narrative separating ML model drivers from rule-based domain scores."""
    risk_drivers = [f for f in contributing_factors if f["impact"] > 0][:3]
    protective = [f for f in contributing_factors if f["impact"] < 0][:2]
    highest_dim = max(risk_indicators.items(), key=lambda kv: kv[1]["score"])

    parts = [
        f"[ML Model: {model_type}] Forecasts a {delay_probability * 100:.1f}% probability of missing the planned deadline "
        f"({risk_category} Risk)."
    ]
    if risk_drivers:
        parts.append("Top SHAP risk-increasing drivers: " + ", ".join(d["label"] for d in risk_drivers) + ".")
    if protective:
        parts.append("SHAP risk-mitigating factors: " + ", ".join(p["label"] for p in protective) + ".")
    parts.append(
        f"[Rule-Based Domain Engine] Composite risk score is {overall_score:.1f}/100; highest dimensional exposure is "
        f"{highest_dim[0]} ({highest_dim[1]['score']:.1f}/100 - {highest_dim[1]['severity']})."
    )
    return " ".join(parts)


def analyze_project_risk(project_data: Dict[str, Any]) -> Dict[str, Any]:
    """Run Model 2 ML delay inference + SHAP + 5-dimension rule-based scoring + recommendations."""
    pred = predict_project_delay_risk(project_data)
    if not pred.get("success"):
        return pred

    model, _ = load_risk_artifacts()
    engineered = pred["engineered_features"]
    delay_prob = float(pred["delay_probability"])
    risk_category = pred["risk_category"]

    # Adjust overall risk category upwards if severe budget/milestone rule-based risks exist,
    # while preserving raw ML `delay_probability` strictly untouched!
    risk_indicators = compute_risk_indicators(engineered, delay_prob)
    composite = compute_overall_risk_score(delay_prob, risk_indicators)
    contributing_factors = _compute_shap_contributions(
        model=model,
        transformed_vector=pred["transformed_vector"],
        feature_names=pred["feature_names"],
        engineered_features=engineered,
    )
    recommendations = generate_recommendations(engineered, risk_indicators, delay_prob)
    explanation = _build_explanation_summary(
        delay_probability=delay_prob,
        risk_category=risk_category,
        overall_score=composite["overall_risk_score"],
        contributing_factors=contributing_factors,
        risk_indicators=risk_indicators,
        model_type=pred["model_type"],
    )

    return {
        "success": True,
        "delay_probability": delay_prob,
        "delay_prediction": pred["delay_prediction"],
        "decision_threshold": pred["decision_threshold"],
        "risk_category": risk_category,
        "overall_risk_score": composite["overall_risk_score"],
        "risk_severity": composite["risk_severity"],
        "risk_indicators": risk_indicators,
        "contributing_factors": contributing_factors,
        "recommendations": recommendations,
        "explanation": explanation,
        "model_type": pred["model_type"],
        "model_version": pred["model_version"],
        "prediction_source": pred["prediction_source"],
    }
