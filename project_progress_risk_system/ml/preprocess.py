"""Feature engineering and preprocessing pipelines without hardcoded inference defaults."""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import COMPLEXITY_MAP, REAL_MODEL_NUMERIC_FEATURES
from utils.helpers import parse_date_safe, safe_divide


def count_effective_overdue_tasks(
    tasks: List[Dict[str, Any]],
    reference_date: Optional[date] = None,
) -> int:
    """Count tasks that are explicitly Overdue/Blocked OR past their deadline while unfinished."""
    ref = reference_date or date.today()
    overdue_count = 0
    for task in tasks:
        status = str(task.get("status") or "Not Started")
        if status == "Completed":
            continue
        if status in ("Overdue", "Blocked"):
            overdue_count += 1
            continue
        dl = parse_date_safe(task.get("deadline"))
        if dl is not None and dl < ref:
            overdue_count += 1
    return overdue_count


def count_effective_delayed_milestones(
    milestones: List[Dict[str, Any]],
    reference_date: Optional[date] = None,
) -> int:
    """Count milestones explicitly Delayed OR past their deadline while not Completed."""
    ref = reference_date or date.today()
    delayed_count = 0
    for ms in milestones:
        status = str(ms.get("status") or "Pending")
        if status == "Completed":
            continue
        if status == "Delayed":
            delayed_count += 1
            continue
        dl = parse_date_safe(ms.get("deadline"))
        if dl is not None and dl < ref:
            delayed_count += 1
    return delayed_count


def engineer_project_features(records: pd.DataFrame | Dict[str, Any] | Iterable[Dict[str, Any]]) -> pd.DataFrame:
    """Compute leak-free snapshot features matching the real-world canonical model schema.

    Missing optional historical/resource fields remain NaN so the fitted SimpleImputer
    handles them using real training medians rather than arbitrary hard-coded constants.
    """
    if isinstance(records, dict):
        df = pd.DataFrame([records])
    elif isinstance(records, pd.DataFrame):
        df = records.copy()
    else:
        df = pd.DataFrame(list(records))

    if "complexity_score" not in df.columns:
        comp_col = df.get("project_complexity", pd.Series(["Medium"] * len(df), index=df.index))
        df["complexity_score"] = comp_col.map(COMPLEXITY_MAP).fillna(2).astype(float)

    if "project_type" not in df.columns:
        df["project_type"] = "Software Development"
    df["project_type"] = df["project_type"].fillna("Software Development").astype(str)

    core_defaults = {
        "total_tasks": 0.0,
        "completed_tasks": 0.0,
        "overdue_tasks": 0.0,
        "in_progress_tasks": np.nan,
        "in_review_tasks": np.nan,
        "total_milestones": 0.0,
        "completed_milestones": 0.0,
        "delayed_milestones": 0.0,
        "planned_duration": 1.0,
        "elapsed_duration": 0.0,
        "budget": np.nan,
        "budget_spent": 0.0,
        "resource_utilization": np.nan,
        "historical_completion_rate": np.nan,
        "historical_velocity": np.nan,
        "historical_delay_rate": np.nan,
        "board_prior_sprints": 0.0,
        "started_share": np.nan,
        "in_review_ratio": np.nan,
        "carried_in_ratio": np.nan,
        "bug_ratio": np.nan,
    }
    for col, default_val in core_defaults.items():
        if col not in df.columns:
            df[col] = default_val
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if "pending_tasks" not in df.columns:
        df["pending_tasks"] = np.maximum(0.0, df["total_tasks"] - df["completed_tasks"])
    else:
        df["pending_tasks"] = pd.to_numeric(df["pending_tasks"], errors="coerce").fillna(
            np.maximum(0.0, df["total_tasks"] - df["completed_tasks"])
        )

    if "remaining_duration" not in df.columns:
        df["remaining_duration"] = np.maximum(0.0, df["planned_duration"] - df["elapsed_duration"])

    df["budget_utilization"] = df.apply(
        lambda r: r["budget_utilization"]
        if pd.notna(r.get("budget_utilization"))
        else (safe_divide(r["budget_spent"], r["budget"], 0.0) if pd.notna(r["budget"]) and r["budget"] > 0 else np.nan),
        axis=1,
    )
    df["task_completion_rate"] = df.apply(
        lambda r: r["task_completion_rate"]
        if pd.notna(r.get("task_completion_rate"))
        else safe_divide(r["completed_tasks"], r["total_tasks"], 0.0),
        axis=1,
    )
    df["milestone_completion_rate"] = df.apply(
        lambda r: safe_divide(r["completed_milestones"], r["total_milestones"], 0.0), axis=1
    )
    df["overdue_task_ratio"] = df.apply(
        lambda r: r["overdue_task_ratio"]
        if pd.notna(r.get("overdue_task_ratio"))
        else safe_divide(r["overdue_tasks"], r["total_tasks"], 0.0),
        axis=1,
    )
    df["pending_task_ratio"] = df.apply(
        lambda r: safe_divide(r["pending_tasks"], r["total_tasks"], 0.0),
        axis=1,
    )
    df["delayed_milestone_ratio"] = df.apply(
        lambda r: safe_divide(r["delayed_milestones"], r["total_milestones"], 0.0), axis=1
    )
    df["time_elapsed_ratio"] = df.apply(
        lambda r: r["time_elapsed_ratio"]
        if pd.notna(r.get("time_elapsed_ratio"))
        else safe_divide(r["elapsed_duration"], r["planned_duration"], 0.0),
        axis=1,
    )
    df["schedule_deviation"] = np.round(df["time_elapsed_ratio"] - df["task_completion_rate"], 4)
    df["deadline_proximity"] = np.round(
        1.0 - df.apply(lambda r: safe_divide(r["remaining_duration"], r["planned_duration"], 0.0), axis=1),
        4,
    )
    df["log_total_tasks"] = np.round(np.log1p(np.maximum(0.0, df["total_tasks"])), 4)
    df["log_planned_duration"] = np.round(np.log1p(np.maximum(0.0, df["planned_duration"])), 4)
    df["log_prior_cycles"] = np.round(np.log1p(np.maximum(0.0, df["board_prior_sprints"])), 4)

    # Derive started_share from in_progress_tasks if provided
    df["started_share"] = np.where(
        df["started_share"].notna(),
        df["started_share"],
        np.where(
            df["in_progress_tasks"].notna() & (df["total_tasks"] > 0),
            df["in_progress_tasks"] / np.maximum(df["total_tasks"], 1.0),
            np.nan,
        ),
    )

    # If historical_completion_rate wasn't supplied, fall back to historical_velocity if supplied
    df["historical_completion_rate"] = np.where(
        df["historical_completion_rate"].notna(),
        df["historical_completion_rate"],
        df["historical_velocity"],
    )

    return df


def _build_preprocessor(numeric_features: List[str], categorical_features: List[str]) -> ColumnTransformer:
    transformers = [
        (
            "num",
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            ),
            numeric_features,
        )
    ]
    if categorical_features:
        transformers.append(
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_features,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_progress_preprocessor() -> ColumnTransformer:
    """Create preprocessing pipeline for Model 1 (Progress Prediction)."""
    return _build_preprocessor(REAL_MODEL_NUMERIC_FEATURES, [])


def build_risk_preprocessor() -> ColumnTransformer:
    """Create preprocessing pipeline for Model 2 (Delay Prediction)."""
    return _build_preprocessor(REAL_MODEL_NUMERIC_FEATURES, [])


def get_feature_names_out(preprocessor: ColumnTransformer) -> List[str]:
    """Extract clean transformed feature names from a fitted ColumnTransformer."""
    try:
        names = preprocessor.get_feature_names_out()
        return [str(n).replace("num__", "").replace("cat__", "") for n in names]
    except Exception:
        return []
