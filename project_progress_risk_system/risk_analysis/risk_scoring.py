"""Quantitative multi-dimensional risk scoring across Schedule, Budget, Task, Milestone, and Performance."""

from __future__ import annotations

from typing import Any, Dict

from utils.helpers import clamp


def _severity_label(score: float) -> str:
    if score >= 75.0:
        return "Critical"
    if score >= 55.0:
        return "High"
    if score >= 30.0:
        return "Medium"
    return "Low"


def compute_risk_indicators(
    engineered_features: Dict[str, Any],
    delay_probability: float,
) -> Dict[str, Dict[str, Any]]:
    """Calculate 0-100 risk indicators for all five project risk dimensions."""
    sched_dev = float(engineered_features.get("schedule_deviation", 0.0))
    time_elapsed = float(engineered_features.get("time_elapsed_ratio", 0.0))
    task_rate = float(engineered_features.get("task_completion_rate", 0.0))
    deadline_prox = float(engineered_features.get("deadline_proximity", 0.0))
    budget_util = float(engineered_features.get("budget_utilization", 0.0))
    overdue_ratio = float(engineered_features.get("overdue_task_ratio", 0.0))
    delayed_ms_ratio = float(engineered_features.get("delayed_milestone_ratio", 0.0))
    ms_rate = float(engineered_features.get("milestone_completion_rate", 0.0))
    res_util = float(engineered_features.get("resource_utilization", 0.78))
    complexity = float(engineered_features.get("complexity_score", 2.0))
    hist_delay = float(engineered_features.get("historical_delay_rate", 0.2))

    # 1. Schedule Risk
    schedule_score = clamp(
        (max(0.0, sched_dev) * 140.0)
        + (max(0.0, deadline_prox - 0.65) * (1.0 - task_rate) * 90.0)
        + (max(0.0, time_elapsed - 1.0) * 60.0),
        0.0,
        100.0,
    )

    # 2. Budget Risk
    budget_gap = max(0.0, budget_util - max(task_rate, time_elapsed, 0.10))
    budget_overrun = max(0.0, budget_util - 1.0)
    budget_score = clamp(
        (budget_gap * 125.0) + (budget_overrun * 110.0) + (max(0.0, budget_util - 0.85) * 45.0),
        0.0,
        100.0,
    )

    # 3. Task Completion Risk
    incomplete_pressure = max(0.0, (1.0 - task_rate) * deadline_prox)
    task_score = clamp(
        (overdue_ratio * 210.0) + (incomplete_pressure * 55.0),
        0.0,
        100.0,
    )

    # 4. Milestone Risk
    milestone_lag = max(0.0, time_elapsed - ms_rate)
    milestone_score = clamp(
        (delayed_ms_ratio * 195.0) + (milestone_lag * 55.0),
        0.0,
        100.0,
    )

    # 5. Performance Risk (resource stress, complexity, historical delay rate, ML probability)
    overload_penalty = max(0.0, res_util - 0.90) * 160.0
    underload_penalty = max(0.0, 0.55 - res_util) * 100.0
    complexity_pressure = ((complexity - 1.0) / 3.0) * 28.0
    performance_score = clamp(
        (delay_probability * 52.0) + overload_penalty + underload_penalty + complexity_pressure + (hist_delay * 32.0),
        0.0,
        100.0,
    )

    raw_scores = {
        "Schedule Risk": round(schedule_score, 1),
        "Budget Risk": round(budget_score, 1),
        "Task Completion Risk": round(task_score, 1),
        "Milestone Risk": round(milestone_score, 1),
        "Performance Risk": round(performance_score, 1),
    }

    return {
        name: {"score": val, "severity": _severity_label(val)}
        for name, val in raw_scores.items()
    }


def compute_overall_risk_score(
    delay_probability: float,
    risk_indicators: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Combine ML delay probability with dimensional risk indicators into a 0-100 score."""
    avg_indicator = sum(v["score"] for v in risk_indicators.values()) / max(len(risk_indicators), 1)
    overall = clamp(0.55 * (delay_probability * 100.0) + 0.45 * avg_indicator, 0.0, 100.0)
    overall = round(overall, 1)
    return {
        "overall_risk_score": overall,
        "risk_severity": _severity_label(overall),
    }
