"""Feature engineering and scikit-learn preprocessing pipelines for both ML objectives."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (
    COMPLEXITY_MAP,
    PROGRESS_CATEGORICAL_FEATURES,
    PROGRESS_NUMERIC_FEATURES,
    RISK_CATEGORICAL_FEATURES,
    RISK_NUMERIC_FEATURES,
)
from utils.helpers import safe_divide


def engineer_project_features(records: pd.DataFrame | Dict[str, Any] | Iterable[Dict[str, Any]]) -> pd.DataFrame:
    """Compute leak-free derived snapshot features from raw project attributes.

    Accepts a DataFrame, a single project dict, or an iterable of project dicts.
    """
    if isinstance(records, dict):
        df = pd.DataFrame([records])
    elif isinstance(records, pd.DataFrame):
        df = records.copy()
    else:
        df = pd.DataFrame(list(records))

    # Complexity mapping
    if "complexity_score" not in df.columns:
        comp_col = df.get("project_complexity", pd.Series(["Medium"] * len(df), index=df.index))
        df["complexity_score"] = comp_col.map(COMPLEXITY_MAP).fillna(2).astype(float)

    if "project_type" not in df.columns:
        df["project_type"] = "Software Development"
    df["project_type"] = df["project_type"].fillna("Software Development").astype(str)

    # Ensure numeric baseline columns exist
    numeric_defaults = {
        "total_tasks": 0.0,
        "completed_tasks": 0.0,
        "overdue_tasks": 0.0,
        "total_milestones": 0.0,
        "completed_milestones": 0.0,
        "delayed_milestones": 0.0,
        "planned_duration": 1.0,
        "elapsed_duration": 0.0,
        "budget": 0.0,
        "budget_spent": 0.0,
        "resource_utilization": 0.78,
        "historical_velocity": 1.0,
        "historical_delay_rate": 0.20,
    }
    for col, default_val in numeric_defaults.items():
        if col not in df.columns:
            df[col] = default_val
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Fill optional historical / resource fields sensibly only if missing (imputer also handles NaNs)
    df["resource_utilization"] = df["resource_utilization"].fillna(0.78)
    df["historical_velocity"] = df["historical_velocity"].fillna(1.0)
    df["historical_delay_rate"] = df["historical_delay_rate"].fillna(0.20)
    df["budget_spent"] = df["budget_spent"].fillna(0.0)

    if "pending_tasks" not in df.columns:
        df["pending_tasks"] = np.maximum(0.0, df["total_tasks"] - df["completed_tasks"])
    else:
        df["pending_tasks"] = pd.to_numeric(df["pending_tasks"], errors="coerce").fillna(
            np.maximum(0.0, df["total_tasks"] - df["completed_tasks"])
        )

    if "remaining_duration" not in df.columns:
        df["remaining_duration"] = np.maximum(0.0, df["planned_duration"] - df["elapsed_duration"])

    # Derived ratios
    df["budget_utilization"] = df.apply(
        lambda r: r["budget_utilization"]
        if pd.notna(r.get("budget_utilization"))
        else safe_divide(r["budget_spent"], r["budget"], 0.0),
        axis=1,
    )
    df["task_completion_rate"] = df.apply(
        lambda r: safe_divide(r["completed_tasks"], r["total_tasks"], 0.0), axis=1
    )
    df["milestone_completion_rate"] = df.apply(
        lambda r: safe_divide(r["completed_milestones"], r["total_milestones"], 0.0), axis=1
    )
    df["overdue_task_ratio"] = df.apply(
        lambda r: safe_divide(r["overdue_tasks"], r["total_tasks"], 0.0), axis=1
    )
    df["delayed_milestone_ratio"] = df.apply(
        lambda r: safe_divide(r["delayed_milestones"], r["total_milestones"], 0.0), axis=1
    )
    df["time_elapsed_ratio"] = df.apply(
        lambda r: safe_divide(r["elapsed_duration"], r["planned_duration"], 0.0), axis=1
    )
    df["schedule_deviation"] = np.round(df["time_elapsed_ratio"] - df["task_completion_rate"], 4)
    df["deadline_proximity"] = np.round(
        1.0 - df.apply(lambda r: safe_divide(r["remaining_duration"], r["planned_duration"], 0.0), axis=1),
        4,
    )

    return df


def _build_preprocessor(numeric_features: List[str], categorical_features: List[str]) -> ColumnTransformer:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_features),
            ("cat", categorical_pipe, categorical_features),
        ],
        remainder="drop",
    )


def build_progress_preprocessor() -> ColumnTransformer:
    """Create the preprocessing pipeline for Objective A (Progress Estimation)."""
    return _build_preprocessor(PROGRESS_NUMERIC_FEATURES, PROGRESS_CATEGORICAL_FEATURES)


def build_risk_preprocessor() -> ColumnTransformer:
    """Create the preprocessing pipeline for Objective B (Delay Risk Classification)."""
    return _build_preprocessor(RISK_NUMERIC_FEATURES, RISK_CATEGORICAL_FEATURES)


def get_feature_names_out(preprocessor: ColumnTransformer) -> List[str]:
    """Extract clean transformed feature names from a fitted ColumnTransformer."""
    try:
        names = preprocessor.get_feature_names_out()
        return [str(n).replace("num__", "").replace("cat__", "") for n in names]
    except Exception:
        return []
