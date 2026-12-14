"""Quantitative 5-dimensional risk scoring across Schedule, Budget, Task, Milestone, and Resource Risk."""

from __future__ import annotations

from typing import Any, Dict

from config import RISK_SCORE_THRESHOLDS
from utils.helpers import clamp


def _severity_label(score: float) -> str:
    """Unified severity banding consistent with UI risk charts."""
    if score >= RISK_SCORE_THRESHOLDS["high_max"]:
        return "Critical"
    if score >= RISK_SCORE_THRESHOLDS["medium_max"]:
        return "High"
    if score >= RISK_SCORE_THRESHOLDS["low_max"]:
        return "Medium"
    return "Low"


def compute_risk_indicators(
    engineered_features: Dict[str, Any],
    delay_probability: float,
) -> Dict[str, Dict[str, Any]]:
    """Calculate rule-based 0-100 risk indicators for all five risk dimensions."""
    sched_dev = float(engineered_features.get("schedule_deviation", 0.0) or 0.0)
    time_elapsed = float(engineered_features.get("time_elapsed_ratio", 0.0) or 0.0)
    task_rate = float(engineered_features.get("task_completion_rate", 0.0) or 0.0)
    deadline_prox = float(engineered_features.get("deadline_proximity", 0.0) or 0.0)

    raw_budget_util = engineered_features.get("budget_utilization")
    budget_util = float(raw_budget_util) if raw_budget_util is not None and raw_budget_util == raw_budget_util else 0.0

    overdue_ratio = float(engineered_features.get("overdue_task_ratio", 0.0) or 0.0)
    delayed_ms_ratio = float(engineered_features.get("delayed_milestone_ratio", 0.0) or 0.0)
    ms_rate = float(engineered_features.get("milestone_completion_rate", 0.0) or 0.0)

    raw_res_util = engineered_features.get("resource_utilization")
    res_util = float(raw_res_util) if raw_res_util is not None and raw_res_util == raw_res_util else 0.78

    complexity = float(engineered_features.get("complexity_score", 2.0) or 2.0)
    raw_hist = engineered_features.get("historical_completion_rate")
    hist_lag = max(0.0, 1.0 - float(raw_hist)) if raw_hist is not None and raw_hist == raw_hist else 0.25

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

    # 5. Resource Risk (overload, underutilization, complexity & historical delivery drag)
    overload_penalty = max(0.0, res_util - 0.90) * 165.0
    underload_penalty = max(0.0, 0.55 - res_util) * 100.0
    complexity_pressure = ((complexity - 1.0) / 3.0) * 28.0
    resource_score = clamp(
        (delay_probability * 42.0) + overload_penalty + underload_penalty + complexity_pressure + (hist_lag * 25.0),
        0.0,
        100.0,
    )

    raw_scores = {
        "Schedule Risk": round(schedule_score, 1),
        "Budget Risk": round(budget_score, 1),
        "Task Completion Risk": round(task_score, 1),
        "Milestone Risk": round(milestone_score, 1),
        "Resource Risk": round(resource_score, 1),
    }

    return {
        name: {
            "score": val,
            "severity": _severity_label(val),
            "source": "Rule-based domain heuristic",
        }
        for name, val in raw_scores.items()
    }


def compute_overall_risk_score(
    delay_probability: float,
    risk_indicators: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Combine ML delay probability (55%) with rule-based 5D risk indicators (45%)."""
    avg_indicator = sum(v["score"] for v in risk_indicators.values()) / max(len(risk_indicators), 1)
    overall = round(clamp(0.55 * (delay_probability * 100.0) + 0.45 * avg_indicator, 0.0, 100.0), 1)
    return {
        "overall_risk_score": overall,
        "risk_severity": _severity_label(overall),
    }
