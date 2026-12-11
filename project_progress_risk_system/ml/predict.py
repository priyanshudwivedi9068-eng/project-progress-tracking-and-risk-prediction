"""Runtime ML inference module for Project Progress Estimation and Delay Risk Classification."""

from __future__ import annotations

from datetime import timedelta
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np

from config import (
    DELAY_MODEL_PATH,
    PROGRESS_CATEGORICAL_FEATURES,
    PROGRESS_MODEL_PATH,
    PROGRESS_NUMERIC_FEATURES,
    PROGRESS_PREPROCESSOR_PATH,
    RISK_CATEGORICAL_FEATURES,
    RISK_NUMERIC_FEATURES,
    RISK_PREPROCESSOR_PATH,
    RISK_THRESHOLDS,
)
from ml.preprocess import engineer_project_features, get_feature_names_out
from utils.helpers import clamp, parse_date_safe, safe_divide
from utils.validators import validate_ml_features


@lru_cache(maxsize=1)
def load_progress_artifacts() -> Tuple[Any, Any]:
    """Load and cache Objective A model and preprocessor."""
    if not PROGRESS_MODEL_PATH.exists() or not PROGRESS_PREPROCESSOR_PATH.exists():
        raise FileNotFoundError(
            "Progress prediction model artifacts not found. Run `python -m ml.train_progress` first."
        )
    return joblib.load(PROGRESS_MODEL_PATH), joblib.load(PROGRESS_PREPROCESSOR_PATH)


@lru_cache(maxsize=1)
def load_risk_artifacts() -> Tuple[Any, Any]:
    """Load and cache Objective B model and preprocessor."""
    if not DELAY_MODEL_PATH.exists() or not RISK_PREPROCESSOR_PATH.exists():
        raise FileNotFoundError(
            "Delay risk model artifacts not found. Run `python -m ml.train_risk` first."
        )
    return joblib.load(DELAY_MODEL_PATH), joblib.load(RISK_PREPROCESSOR_PATH)


def clear_model_cache() -> None:
    """Clear cached model artifacts (useful after retraining)."""
    load_progress_artifacts.cache_clear()
    load_risk_artifacts.cache_clear()


def _classify_risk_band(delay_probability: float) -> str:
    if delay_probability >= RISK_THRESHOLDS["medium_max"]:
        return "High"
    if delay_probability >= RISK_THRESHOLDS["low_max"]:
        return "Medium"
    return "Low"


def _derive_progress_status(
    actual_progress: float,
    estimated_progress: float,
    schedule_deviation_pct: float,
    overdue_tasks: float,
) -> str:
    if estimated_progress >= 98.0 and overdue_tasks == 0:
        return "Completed"
    if schedule_deviation_pct > 15.0 or overdue_tasks >= 3:
        return "Behind Schedule"
    if schedule_deviation_pct > 5.0 or (actual_progress - estimated_progress) > 8.0:
        return "Slightly Behind"
    if schedule_deviation_pct < -5.0:
        return "Ahead of Schedule"
    return "On Track"


def _estimate_completion_date(
    project_data: Dict[str, Any],
    estimated_progress: float,
    elapsed_duration: float,
    planned_duration: float,
) -> Optional[str]:
    start_d = parse_date_safe(project_data.get("start_date"))
    if not start_d or elapsed_duration <= 0 or estimated_progress <= 1.0:
        return None
    projected_total_days = int(round((elapsed_duration / max(estimated_progress / 100.0, 0.05))))
    projected_total_days = max(projected_total_days, int(elapsed_duration))
    # Cap absurdly distant extrapolations at 3x planned duration
    projected_total_days = min(projected_total_days, int(max(planned_duration * 3, 365 * 5)))
    return (start_d + timedelta(days=projected_total_days)).isoformat()


def predict_project_progress(project_data: Dict[str, Any]) -> Dict[str, Any]:
    """Run Objective A ML model to predict project progress and schedule metrics."""
    engineered = engineer_project_features(project_data)
    row_dict = engineered.iloc[0].to_dict()

    is_valid, issues = validate_ml_features(row_dict, PROGRESS_NUMERIC_FEATURES)
    if not is_valid:
        return {
            "success": False,
            "error": "Insufficient or invalid project data for progress prediction.",
            "validation_issues": issues,
        }

    model, preprocessor = load_progress_artifacts()
    feature_cols = PROGRESS_NUMERIC_FEATURES + PROGRESS_CATEGORICAL_FEATURES
    X_t = preprocessor.transform(engineered[feature_cols])

    ml_progress = round(clamp(float(model.predict(X_t)[0]), 0.0, 100.0), 2)
    actual_progress = round(safe_divide(row_dict["completed_tasks"], row_dict["total_tasks"], 0.0) * 100.0, 2)
    remaining_work_pct = round(max(0.0, 100.0 - ml_progress), 2)
    expected_time_pct = round(
        clamp(safe_divide(row_dict["elapsed_duration"], row_dict["planned_duration"], 0.0) * 100.0, 0.0, 150.0),
        2,
    )
    schedule_deviation_pct = round(expected_time_pct - ml_progress, 2)

    status = _derive_progress_status(
        actual_progress=actual_progress,
        estimated_progress=ml_progress,
        schedule_deviation_pct=schedule_deviation_pct,
        overdue_tasks=float(row_dict["overdue_tasks"]),
    )
    expected_completion_date = _estimate_completion_date(
        project_data=project_data,
        estimated_progress=ml_progress,
        elapsed_duration=float(row_dict["elapsed_duration"]),
        planned_duration=float(row_dict["planned_duration"]),
    )

    return {
        "success": True,
        "actual_progress": actual_progress,
        "estimated_progress": ml_progress,
        "progress_gap": round(ml_progress - actual_progress, 2),
        "progress_status": status,
        "remaining_work_pct": remaining_work_pct,
        "expected_time_progress_pct": expected_time_pct,
        "schedule_deviation_pct": schedule_deviation_pct,
        "expected_completion_date": expected_completion_date,
        "model_type": type(model).__name__,
    }


def predict_project_delay_risk(project_data: Dict[str, Any]) -> Dict[str, Any]:
    """Run Objective B ML model to predict delay probability and risk classification."""
    engineered = engineer_project_features(project_data)
    row_dict = engineered.iloc[0].to_dict()

    is_valid, issues = validate_ml_features(row_dict, RISK_NUMERIC_FEATURES)
    if not is_valid:
        return {
            "success": False,
            "error": "Insufficient or invalid project data for delay risk prediction.",
            "validation_issues": issues,
        }

    model, preprocessor = load_risk_artifacts()
    feature_cols = RISK_NUMERIC_FEATURES + RISK_CATEGORICAL_FEATURES
    X_t = preprocessor.transform(engineered[feature_cols])
    feature_names = get_feature_names_out(preprocessor)

    delay_prob = round(clamp(float(model.predict_proba(X_t)[0][1]), 0.0, 1.0), 4)
    delay_pred = int(delay_prob >= 0.50)
    risk_category = _classify_risk_band(delay_prob)

    return {
        "success": True,
        "delay_probability": delay_prob,
        "delay_prediction": delay_pred,
        "risk_category": risk_category,
        "model_type": type(model).__name__,
        "engineered_features": row_dict,
        "transformed_vector": X_t,
        "feature_names": feature_names,
    }
