"""Realistic synthetic project-management dataset generator and EDA summary tool.

Note:
    Synthetic data is clearly marked with `data_source='synthetic'` and is intended
    solely for initial development and baseline model training when historical
    organization data is unavailable. Synthetic performance metrics must never be
    presented as real-world validation accuracy.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from config import (
    COMPLEXITY_LEVELS,
    COMPLEXITY_MAP,
    EDA_SUMMARY_PATH,
    PROJECT_TYPES,
    RANDOM_SEED,
    SYNTHETIC_DATASET_PATH,
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def generate_synthetic_dataset(
    n_samples: int = 2500,
    seed: int = RANDOM_SEED,
    output_path: Path = SYNTHETIC_DATASET_PATH,
) -> pd.DataFrame:
    """Generate a realistic, non-trivial synthetic project dataset with zero target leakage."""
    rng = np.random.default_rng(seed)

    project_ids = [f"SYN-{i + 1:04d}" for i in range(n_samples)]
    project_types = rng.choice(PROJECT_TYPES, size=n_samples, p=[0.28, 0.16, 0.18, 0.14, 0.14, 0.10])
    complexities = rng.choice(COMPLEXITY_LEVELS, size=n_samples, p=[0.20, 0.38, 0.28, 0.14])
    complexity_score = np.array([COMPLEXITY_MAP[c] for c in complexities], dtype=float)

    # Project scale driven partly by complexity
    base_tasks = rng.integers(12, 55, size=n_samples) + (complexity_score * rng.integers(5, 22, size=n_samples))
    total_tasks = np.clip(base_tasks.astype(int), 10, 180)

    total_milestones = np.clip(
        np.round(total_tasks / rng.uniform(5.0, 9.0, size=n_samples)).astype(int),
        3,
        24,
    )

    planned_duration = np.clip(
        np.round(rng.uniform(30, 220, size=n_samples) + complexity_score * 35).astype(int),
        21,
        420,
    )

    # Project lifecycle stage (fraction of planned duration elapsed, some running past deadline)
    time_elapsed_ratio = np.clip(rng.beta(2.2, 2.0, size=n_samples) * 1.28, 0.05, 1.35)
    elapsed_duration = np.maximum(1, np.round(planned_duration * time_elapsed_ratio).astype(int))
    remaining_duration = np.maximum(0, planned_duration - elapsed_duration)

    # Historical organizational patterns
    historical_velocity = np.clip(rng.normal(1.0, 0.18, size=n_samples) - 0.04 * (complexity_score - 2), 0.55, 1.45)
    historical_delay_rate = np.clip(
        0.12 + 0.07 * (complexity_score - 1) + rng.normal(0.0, 0.08, size=n_samples),
        0.02,
        0.75,
    )

    # Budget and resource utilization
    budget = np.round(
        (total_tasks * rng.uniform(1200, 3800, size=n_samples)) * (1.0 + 0.18 * (complexity_score - 1)),
        2,
    )
    resource_utilization = np.clip(rng.normal(0.78, 0.16, size=n_samples) + 0.04 * (complexity_score - 2), 0.30, 1.25)

    # Underlying execution efficiency (determines how fast tasks/milestones get done relative to time)
    execution_efficiency = np.clip(
        historical_velocity
        - 0.06 * (complexity_score - 2)
        - 0.25 * np.maximum(0.0, resource_utilization - 0.95)
        - 0.20 * np.maximum(0.0, 0.55 - resource_utilization)
        + rng.normal(0.0, 0.14, size=n_samples),
        0.35,
        1.35,
    )

    # Task completion dynamics
    raw_task_rate = np.clip(time_elapsed_ratio * execution_efficiency + rng.normal(0.0, 0.06, size=n_samples), 0.02, 0.99)
    completed_tasks = np.clip(np.round(total_tasks * raw_task_rate).astype(int), 0, total_tasks)
    pending_tasks = total_tasks - completed_tasks

    # Overdue tasks: subset of pending tasks when schedule slips or velocity lags
    slip_pressure = np.clip(time_elapsed_ratio - raw_task_rate + 0.12 * (complexity_score - 1) * 0.4, 0.0, 0.85)
    overdue_share_of_pending = np.clip(
        rng.beta(1.5, 4.0, size=n_samples) + 0.75 * slip_pressure,
        0.0,
        0.95,
    )
    overdue_tasks = np.clip(np.round(pending_tasks * overdue_share_of_pending).astype(int), 0, pending_tasks)

    # Milestone dynamics (milestones lag behind raw task completion under high complexity / overdue drag)
    overdue_task_ratio = overdue_tasks / np.maximum(total_tasks, 1)
    task_completion_rate = completed_tasks / np.maximum(total_tasks, 1)

    milestone_progress_prob = np.clip(
        task_completion_rate * 0.92 - 0.35 * overdue_task_ratio + rng.normal(0.0, 0.07, size=n_samples),
        0.0,
        1.0,
    )
    completed_milestones = np.clip(np.round(total_milestones * milestone_progress_prob).astype(int), 0, total_milestones)
    remaining_milestones = total_milestones - completed_milestones

    delayed_milestone_prob = np.clip(
        0.05 + 1.15 * overdue_task_ratio + 0.45 * np.maximum(0.0, time_elapsed_ratio - task_completion_rate),
        0.0,
        0.95,
    )
    delayed_milestones = np.clip(
        np.round(remaining_milestones * delayed_milestone_prob * rng.uniform(0.5, 1.2, size=n_samples)).astype(int),
        0,
        remaining_milestones,
    )

    milestone_completion_rate = completed_milestones / np.maximum(total_milestones, 1)
    delayed_milestone_ratio = delayed_milestones / np.maximum(total_milestones, 1)

    # Budget spent correlates with elapsed time, task completion, and rework/slippage overruns
    rework_factor = 1.0 + 0.45 * overdue_task_ratio + 0.25 * delayed_milestone_ratio + 0.06 * (complexity_score - 1)
    budget_utilization = np.clip(
        (0.55 * time_elapsed_ratio + 0.45 * task_completion_rate) * rework_factor + rng.normal(0.0, 0.07, size=n_samples),
        0.05,
        1.55,
    )
    budget_spent = np.round(budget * budget_utilization, 2)

    # Observable schedule & deadline features (strictly snapshot-time observable, no future leakage)
    schedule_deviation = np.round(time_elapsed_ratio - task_completion_rate, 4)
    deadline_proximity = np.round(1.0 - (remaining_duration / np.maximum(planned_duration, 1)), 4)

    # Actual deterministic task progress (%)
    actual_progress = np.round(task_completion_rate * 100.0, 2)

    # Objective A Target: True Estimated Project Progress (%)
    # Combines task completion, milestone gates, rework/overdue drag, budget efficiency, and complexity drag.
    rework_drag = (
        18.0 * overdue_task_ratio
        + 14.0 * delayed_milestone_ratio
        + 6.0 * np.maximum(0.0, budget_utilization - time_elapsed_ratio - 0.15)
    )
    latent_progress = (
        54.0 * task_completion_rate
        + 34.0 * milestone_completion_rate
        + 12.0 * np.minimum(time_elapsed_ratio, 1.0) * np.minimum(execution_efficiency, 1.1)
        - rework_drag
        - 1.8 * (complexity_score - 2)
        + rng.normal(0.0, 2.4, size=n_samples)
    )
    estimated_progress = np.round(np.clip(latent_progress, 1.0, 99.5), 2)

    # Objective B Target: Delay Status (0 = On-Track, 1 = Delayed) & Risk Category (Low / Medium / High)
    # Driven strictly by current snapshot risk pressures + natural project uncertainty (NO target leakage).
    budget_overburn = np.maximum(0.0, budget_utilization - np.maximum(task_completion_rate, 0.15) - 0.10)
    resource_stress = np.maximum(0.0, resource_utilization - 0.92) + 0.6 * np.maximum(0.0, 0.50 - resource_utilization)

    delay_logit = (
        -2.35
        + 5.20 * overdue_task_ratio
        + 3.60 * delayed_milestone_ratio
        + 3.40 * np.maximum(0.0, schedule_deviation)
        - 1.30 * np.maximum(0.0, -schedule_deviation)
        + 2.40 * budget_overburn
        + 2.10 * resource_stress
        + 0.42 * (complexity_score - 2)
        + 1.35 * historical_delay_rate
        + 0.95 * np.maximum(0.0, deadline_proximity - 0.65) * (1.0 - task_completion_rate)
        + rng.normal(0.0, 0.45, size=n_samples)
    )
    true_delay_prob = _sigmoid(delay_logit)
    delay_status = rng.binomial(1, true_delay_prob)

    # Risk category reflects continuous underlying risk exposure (aligned with probability bands)
    risk_category = np.where(
        true_delay_prob >= 0.65,
        "High",
        np.where(true_delay_prob >= 0.35, "Medium", "Low"),
    )

    df = pd.DataFrame(
        {
            "project_id": project_ids,
            "project_type": project_types,
            "project_complexity": complexities,
            "complexity_score": complexity_score.astype(int),
            "total_tasks": total_tasks,
            "completed_tasks": completed_tasks,
            "pending_tasks": pending_tasks,
            "overdue_tasks": overdue_tasks,
            "total_milestones": total_milestones,
            "completed_milestones": completed_milestones,
            "delayed_milestones": delayed_milestones,
            "planned_duration": planned_duration,
            "elapsed_duration": elapsed_duration,
            "remaining_duration": remaining_duration,
            "budget": budget,
            "budget_spent": budget_spent,
            "budget_utilization": np.round(budget_utilization, 4),
            "task_completion_rate": np.round(task_completion_rate, 4),
            "milestone_completion_rate": np.round(milestone_completion_rate, 4),
            "overdue_task_ratio": np.round(overdue_task_ratio, 4),
            "delayed_milestone_ratio": np.round(delayed_milestone_ratio, 4),
            "time_elapsed_ratio": np.round(time_elapsed_ratio, 4),
            "resource_utilization": np.round(resource_utilization, 4),
            "historical_velocity": np.round(historical_velocity, 4),
            "historical_delay_rate": np.round(historical_delay_rate, 4),
            "schedule_deviation": schedule_deviation,
            "deadline_proximity": deadline_proximity,
            "actual_progress": actual_progress,
            "estimated_progress": estimated_progress,
            "delay_status": delay_status,
            "risk_category": risk_category,
            "data_source": "synthetic",
        }
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def run_eda(df: pd.DataFrame, summary_path: Path = EDA_SUMMARY_PATH) -> Dict[str, Any]:
    """Compute exploratory data analysis statistics and save a structured summary JSON."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # Correlations with targets
    progress_corr = (
        df[numeric_cols]
        .corr(numeric_only=True)["estimated_progress"]
        .drop(labels=["estimated_progress"], errors="ignore")
        .sort_values(key=lambda s: s.abs(), ascending=False)
        .round(4)
        .to_dict()
    )
    delay_corr = (
        df[numeric_cols]
        .corr(numeric_only=True)["delay_status"]
        .drop(labels=["delay_status"], errors="ignore")
        .sort_values(key=lambda s: s.abs(), ascending=False)
        .round(4)
        .to_dict()
    )

    summary: Dict[str, Any] = {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "data_source": "synthetic",
        "missing_values": {col: int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0},
        "delay_status_distribution": {
            str(k): int(v) for k, v in df["delay_status"].value_counts().sort_index().items()
        },
        "delay_rate": round(float(df["delay_status"].mean()), 4),
        "risk_category_distribution": {
            str(k): int(v) for k, v in df["risk_category"].value_counts().items()
        },
        "project_type_distribution": {
            str(k): int(v) for k, v in df["project_type"].value_counts().items()
        },
        "complexity_distribution": {
            str(k): int(v) for k, v in df["project_complexity"].value_counts().items()
        },
        "actual_vs_estimated_progress": {
            "actual_mean": round(float(df["actual_progress"].mean()), 2),
            "estimated_mean": round(float(df["estimated_progress"].mean()), 2),
            "mean_abs_gap": round(float((df["actual_progress"] - df["estimated_progress"]).abs().mean()), 2),
        },
        "top_progress_correlations": dict(list(progress_corr.items())[:10]),
        "top_delay_correlations": dict(list(delay_corr.items())[:10]),
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    dataset = generate_synthetic_dataset()
    eda = run_eda(dataset)
    print(f"Generated dataset: {len(dataset)} rows -> {SYNTHETIC_DATASET_PATH}")
    print("Delay status distribution:", eda["delay_status_distribution"], f"(rate={eda['delay_rate']})")
    print("Risk category distribution:", eda["risk_category_distribution"])
    print("Actual vs Estimated progress:", eda["actual_vs_estimated_progress"])
    print("Top delay correlations:", eda["top_delay_correlations"])
