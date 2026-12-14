"""What-If Scenario Simulator recalculating ML progress and delay risk under hypothetical changes."""

from __future__ import annotations

from copy import deepcopy
from datetime import timedelta
from typing import Any, Dict, List

from ml.predict import predict_project_progress
from risk_analysis.risk_engine import analyze_project_risk
from utils.helpers import parse_date_safe


SIMULATION_DISCLAIMER = (
    "Hypothetical ML scenario simulation: reflects how the trained models respond to modified inputs, "
    "not a guaranteed future outcome."
)


def run_what_if_simulation(
    base_project_input: Dict[str, Any],
    extend_deadline_days: int = 0,
    new_resource_utilization: float | None = None,
    budget_adjustment: float = 0.0,
    complete_overdue_tasks: int = 0,
    complete_delayed_milestones: int = 0,
) -> Dict[str, Any]:
    """Simulate hypothetical interventions and compare Original vs Simulated ML forecasts."""
    orig_prog = predict_project_progress(base_project_input)
    orig_risk = analyze_project_risk(base_project_input)
    if not orig_prog.get("success") or not orig_risk.get("success"):
        return {
            "success": False,
            "error": orig_prog.get("error") or orig_risk.get("error") or "Insufficient base project data.",
        }

    sim_input = deepcopy(base_project_input)
    changes: List[str] = []

    if extend_deadline_days != 0:
        old_dur = int(sim_input.get("planned_duration") or 1)
        new_dur = max(1, old_dur + int(extend_deadline_days))
        sim_input["planned_duration"] = new_dur
        dl = parse_date_safe(sim_input.get("deadline"))
        if dl:
            sim_input["deadline"] = (dl + timedelta(days=int(extend_deadline_days))).isoformat()
        changes.append(f"Planned duration adjusted by {extend_deadline_days:+d} days ({old_dur} → {new_dur} days).")

    if new_resource_utilization is not None:
        old_res = sim_input.get("resource_utilization")
        sim_input["resource_utilization"] = round(float(new_resource_utilization), 3)
        old_str = f"{old_res * 100:.0f}%" if isinstance(old_res, (int, float)) else "baseline"
        changes.append(f"Resource utilization adjusted from {old_str} to {new_resource_utilization * 100:.0f}%.")

    if budget_adjustment != 0.0:
        old_budget = float(sim_input.get("budget") or 0.0)
        new_budget = max(1.0, old_budget + float(budget_adjustment))
        sim_input["budget"] = new_budget
        changes.append(f"Total budget adjusted by ${budget_adjustment:+,.0f} (${old_budget:,.0f} → ${new_budget:,.0f}).")

    if complete_overdue_tasks > 0:
        old_over = int(sim_input.get("overdue_tasks") or 0)
        old_comp = int(sim_input.get("completed_tasks") or 0)
        total_t = int(sim_input.get("total_tasks") or 0)
        resolved = min(int(complete_overdue_tasks), old_over)
        if resolved > 0:
            sim_input["overdue_tasks"] = old_over - resolved
            sim_input["completed_tasks"] = min(total_t, old_comp + resolved)
            sim_input["pending_tasks"] = max(0, total_t - sim_input["completed_tasks"])
            changes.append(f"Completed {resolved} overdue task(s) (overdue {old_over} → {sim_input['overdue_tasks']}).")

    if complete_delayed_milestones > 0:
        old_dms = int(sim_input.get("delayed_milestones") or 0)
        old_cms = int(sim_input.get("completed_milestones") or 0)
        total_ms = int(sim_input.get("total_milestones") or 0)
        resolved_ms = min(int(complete_delayed_milestones), old_dms)
        if resolved_ms > 0:
            sim_input["delayed_milestones"] = old_dms - resolved_ms
            sim_input["completed_milestones"] = min(total_ms, old_cms + resolved_ms)
            changes.append(
                f"Completed {resolved_ms} delayed milestone(s) (delayed {old_dms} → {sim_input['delayed_milestones']})."
            )

    if not changes:
        changes.append("No scenario parameters modified; baseline equals simulated output.")

    sim_prog = predict_project_progress(sim_input)
    sim_risk = analyze_project_risk(sim_input)
    if not sim_prog.get("success") or not sim_risk.get("success"):
        return {
            "success": False,
            "error": sim_prog.get("error") or sim_risk.get("error") or "Simulated inputs invalid.",
        }

    prog_delta = round(sim_prog["estimated_progress"] - orig_prog["estimated_progress"], 2)
    prob_delta = round((sim_risk["delay_probability"] - orig_risk["delay_probability"]) * 100.0, 2)
    score_delta = round(sim_risk["overall_risk_score"] - orig_risk["overall_risk_score"], 1)

    return {
        "success": True,
        "disclaimer": SIMULATION_DISCLAIMER,
        "assumptions_changed": changes,
        "original": {
            "estimated_progress": orig_prog["estimated_progress"],
            "actual_progress": orig_prog["actual_progress"],
            "delay_probability_pct": round(orig_risk["delay_probability"] * 100.0, 1),
            "risk_category": orig_risk["risk_category"],
            "overall_risk_score": orig_risk["overall_risk_score"],
            "risk_indicators": orig_risk["risk_indicators"],
        },
        "simulated": {
            "estimated_progress": sim_prog["estimated_progress"],
            "actual_progress": sim_prog["actual_progress"],
            "delay_probability_pct": round(sim_risk["delay_probability"] * 100.0, 1),
            "risk_category": sim_risk["risk_category"],
            "overall_risk_score": sim_risk["overall_risk_score"],
            "risk_indicators": sim_risk["risk_indicators"],
        },
        "deltas": {
            "estimated_progress_delta": prog_delta,
            "delay_probability_delta_pct": prob_delta,
            "overall_risk_score_delta": score_delta,
            "risk_category_shift": f"{orig_risk['risk_category']} → {sim_risk['risk_category']}",
        },
        "explanation": (
            f"Under the simulated assumptions, ML-estimated progress changes by {prog_delta:+.2f} pp "
            f"and predicted delay probability shifts by {prob_delta:+.2f} pp "
            f"({orig_risk['risk_category']} → {sim_risk['risk_category']})."
        ),
    }
