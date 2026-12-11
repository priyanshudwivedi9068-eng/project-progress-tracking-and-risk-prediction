"""Unified risk analysis engine combining ML inference, SHAP explainability, scoring, and actions."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import shap

from ml.predict import load_risk_artifacts, predict_project_delay_risk
from risk_analysis.recommendations import generate_recommendations
from risk_analysis.risk_scoring import compute_overall_risk_score, compute_risk_indicators


FEATURE_DISPLAY_NAMES = {
    "overdue_task_ratio": "Overdue Task Ratio",
    "overdue_tasks": "Overdue Tasks Count",
    "delayed_milestone_ratio": "Delayed Milestone Ratio",
    "delayed_milestones": "Delayed Milestones Count",
    "schedule_deviation": "Schedule Deviation",
    "budget_utilization": "Budget Utilization",
    "task_completion_rate": "Task Completion Rate",
    "milestone_completion_rate": "Milestone Completion Rate",
    "resource_utilization": "Resource Utilization",
    "deadline_proximity": "Deadline Proximity",
    "complexity_score": "Project Complexity",
    "historical_delay_rate": "Historical Delay Rate",
    "remaining_duration": "Remaining Duration (Days)",
    "elapsed_duration": "Elapsed Duration (Days)",
    "planned_duration": "Planned Duration (Days)",
    "pending_tasks": "Pending Tasks Count",
    "completed_tasks": "Completed Tasks Count",
    "total_tasks": "Total Tasks Count",
    "completed_milestones": "Completed Milestones Count",
    "total_milestones": "Total Milestones Count",
    "budget": "Total Budget",
    "budget_spent": "Budget Spent",
}


def _humanize_feature(raw_name: str) -> str:
    if raw_name in FEATURE_DISPLAY_NAMES:
        return FEATURE_DISPLAY_NAMES[raw_name]
    if raw_name.startswith("project_type_"):
        return f"Type: {raw_name.replace('project_type_', '')}"
    return raw_name.replace("_", " ").title()


def _compute_shap_contributions(
    model: Any,
    transformed_vector: np.ndarray,
    feature_names: List[str],
    engineered_features: Dict[str, Any],
    top_n: int = 8,
) -> List[Dict[str, Any]]:
    """Compute per-feature SHAP contributions for the predicted delay risk."""
    shap_vals: np.ndarray | None = None

    try:
        model_name = type(model).__name__
        if "LogisticRegression" in model_name:
            # Exact zero-baseline linear SHAP on standardized features: coef_i * x_i
            coef = np.asarray(model.coef_[0], dtype=float)
            shap_vals = coef * transformed_vector[0]
        elif any(k in model_name for k in ("XGB", "RandomForest", "GradientBoosting")):
            explainer = shap.TreeExplainer(model)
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
        # Skip zero one-hot dummies for non-selected project types unless impactful
        if fname.startswith("project_type_") and abs(float(impact)) < 0.02:
            continue
        raw_val = engineered_features.get(fname)
        factors.append(
            {
                "feature": fname,
                "label": _humanize_feature(fname),
                "impact": round(float(impact), 4),
                "direction": "Increases Risk" if float(impact) > 0 else "Reduces Risk",
                "value": round(float(raw_val), 3) if isinstance(raw_val, (int, float)) else raw_val,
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
) -> str:
    """Synthesize a transparent narrative explaining the ML risk verdict."""
    risk_drivers = [f for f in contributing_factors if f["impact"] > 0][:3]
    protective = [f for f in contributing_factors if f["impact"] < 0][:2]
    highest_dim = max(risk_indicators.items(), key=lambda kv: kv[1]["score"])

    parts = [
        f"The ML delay classifier estimates a {delay_probability * 100:.1f}% probability of delay "
        f"({risk_category} Risk, composite performance risk score {overall_score:.1f}/100)."
    ]
    if risk_drivers:
        driver_labels = ", ".join(d["label"] for d in risk_drivers)
        parts.append(f"Primary risk-increasing drivers identified by model explainability: {driver_labels}.")
    if protective:
        prot_labels = ", ".join(p["label"] for p in protective)
        parts.append(f"Mitigating factors reducing risk: {prot_labels}.")
    parts.append(
        f"Highest dimensional exposure is {highest_dim[0]} ({highest_dim[1]['score']:.1f}/100 - {highest_dim[1]['severity']})."
    )
    return " ".join(parts)


def analyze_project_risk(project_data: Dict[str, Any]) -> Dict[str, Any]:
    """Run complete risk classification, 5-dimension scoring, SHAP explainability, and recommendations."""
    pred = predict_project_delay_risk(project_data)
    if not pred.get("success"):
        return pred

    model, _ = load_risk_artifacts()
    engineered = pred["engineered_features"]
    delay_prob = float(pred["delay_probability"])
    risk_category = pred["risk_category"]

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
    )

    return {
        "success": True,
        "delay_probability": delay_prob,
        "delay_prediction": pred["delay_prediction"],
        "risk_category": risk_category,
        "overall_risk_score": composite["overall_risk_score"],
        "risk_severity": composite["risk_severity"],
        "risk_indicators": risk_indicators,
        "contributing_factors": contributing_factors,
        "recommendations": recommendations,
        "explanation": explanation,
        "model_type": pred["model_type"],
    }
