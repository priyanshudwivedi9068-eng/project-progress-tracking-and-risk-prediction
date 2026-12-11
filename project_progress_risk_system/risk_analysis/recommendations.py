"""Evidence-linked corrective recommendation engine driven by detected project risk factors."""

from __future__ import annotations

from typing import Any, Dict, List


def generate_recommendations(
    engineered_features: Dict[str, Any],
    risk_indicators: Dict[str, Dict[str, Any]],
    delay_probability: float,
) -> List[Dict[str, str]]:
    """Generate actionable, prioritized recommendations tied directly to observed risk drivers."""
    recommendations: List[Dict[str, str]] = []

    overdue_tasks = int(round(float(engineered_features.get("overdue_tasks", 0))))
    overdue_ratio = float(engineered_features.get("overdue_task_ratio", 0.0))
    delayed_ms = int(round(float(engineered_features.get("delayed_milestones", 0))))
    budget_util = float(engineered_features.get("budget_utilization", 0.0))
    task_rate = float(engineered_features.get("task_completion_rate", 0.0))
    sched_dev = float(engineered_features.get("schedule_deviation", 0.0))
    res_util = float(engineered_features.get("resource_utilization", 0.78))
    deadline_prox = float(engineered_features.get("deadline_proximity", 0.0))

    if overdue_tasks > 0 or risk_indicators["Task Completion Risk"]["score"] >= 35.0:
        recommendations.append(
            {
                "risk_area": "Task Completion Risk",
                "priority": "High" if overdue_ratio >= 0.15 or overdue_tasks >= 4 else "Medium",
                "trigger": f"{overdue_tasks} overdue task(s) detected ({overdue_ratio * 100:.1f}% of total tasks).",
                "action": "Review delayed tasks immediately, unblock dependencies, and redistribute workload across available team members.",
            }
        )

    if delayed_ms > 0 or risk_indicators["Milestone Risk"]["score"] >= 35.0:
        recommendations.append(
            {
                "risk_area": "Milestone Risk",
                "priority": "High" if delayed_ms >= 2 else "Medium",
                "trigger": f"{delayed_ms} delayed milestone(s) impacting delivery gates.",
                "action": "Reassess milestone dependencies, isolate critical-path deliverables, and recalibrate downstream timelines.",
            }
        )

    if budget_util > max(task_rate + 0.15, 0.90) or risk_indicators["Budget Risk"]["score"] >= 35.0:
        recommendations.append(
            {
                "risk_area": "Budget Risk",
                "priority": "High" if budget_util >= 1.0 else "Medium",
                "trigger": f"Budget utilization is {budget_util * 100:.1f}% versus {task_rate * 100:.1f}% task completion.",
                "action": "Review expenditure drivers, tighten change-request approvals, and revise remaining budget allocation.",
            }
        )

    if sched_dev > 0.10 or (deadline_prox > 0.75 and task_rate < 0.70):
        recommendations.append(
            {
                "risk_area": "Schedule Risk",
                "priority": "High" if sched_dev > 0.20 else "Medium",
                "trigger": f"Schedule deviation of {sched_dev * 100:.1f}% behind planned timeline pace.",
                "action": "Conduct critical-path triage, defer non-essential scope to Phase 2, and establish weekly recovery checkpoints.",
            }
        )

    if res_util > 0.92:
        recommendations.append(
            {
                "risk_area": "Performance Risk",
                "priority": "High" if res_util >= 1.0 else "Medium",
                "trigger": f"Resource utilization is elevated at {res_util * 100:.1f}% (burnout/bottleneck risk).",
                "action": "Rebalance overloaded assignments, bring in backup capacity, or stagger parallel workstreams.",
            }
        )
    elif res_util < 0.55:
        recommendations.append(
            {
                "risk_area": "Performance Risk",
                "priority": "Medium",
                "trigger": f"Resource utilization is low at {res_util * 100:.1f}%.",
                "action": "Investigate onboarding or dependency bottlenecks preventing assigned team members from executing tasks.",
            }
        )

    if not recommendations:
        if delay_probability < 0.35:
            recommendations.append(
                {
                    "risk_area": "General Governance",
                    "priority": "Low",
                    "trigger": "All five risk indicators remain within healthy thresholds.",
                    "action": "Maintain current sprint cadence, monitor upcoming milestone readiness, and keep weekly status tracking active.",
                }
            )
        else:
            recommendations.append(
                {
                    "risk_area": "Performance Risk",
                    "priority": "Medium",
                    "trigger": f"Moderate composite delay probability ({delay_probability * 100:.1f}%).",
                    "action": "Increase milestone check-in frequency and validate remaining task estimates with technical leads.",
                }
            )

    priority_rank = {"High": 0, "Medium": 1, "Low": 2}
    recommendations.sort(key=lambda r: priority_rank.get(r["priority"], 3))
    return recommendations
