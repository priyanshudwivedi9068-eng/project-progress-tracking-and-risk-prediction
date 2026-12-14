"""Prediction orchestration service linking SQLite project & snapshot data with real-world ML models."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import DATABASE_PATH, REAL_MODEL_NUMERIC_FEATURES
from database import db
from ml.predict import predict_project_progress
from ml.preprocess import (
    count_effective_delayed_milestones,
    count_effective_overdue_tasks,
    engineer_project_features,
)
from risk_analysis.risk_engine import analyze_project_risk
from utils.helpers import compute_duration_days, parse_date_safe


def build_ml_input_from_db(
    project: Dict[str, Any],
    tasks: List[Dict[str, Any]],
    milestones: List[Dict[str, Any]],
    snapshots: Optional[List[Dict[str, Any]]] = None,
    reference_date: Optional[date] = None,
) -> Dict[str, Any]:
    """Assemble live ML feature payload from persisted project, tasks, milestones, and historical snapshots."""
    ref_date = reference_date or date.today()

    total_tasks = len(tasks)
    completed_tasks = sum(1 for t in tasks if t.get("status") == "Completed")
    in_progress_tasks = sum(1 for t in tasks if t.get("status") == "In Progress")
    # Automatically flag unfinished tasks whose deadline has passed as overdue (fixes manual-status dependency)
    overdue_tasks = count_effective_overdue_tasks(tasks, reference_date=ref_date)
    pending_tasks = max(0, total_tasks - completed_tasks)

    total_milestones = len(milestones)
    completed_milestones = sum(1 for m in milestones if m.get("status") == "Completed")
    delayed_milestones = count_effective_delayed_milestones(milestones, reference_date=ref_date)

    planned_duration = project.get("planned_duration") or compute_duration_days(
        project.get("start_date"), project.get("deadline")
    )
    elapsed_duration = project.get("elapsed_duration")
    if elapsed_duration is None and project.get("start_date"):
        start_d = parse_date_safe(project.get("start_date"))
        if start_d:
            elapsed_duration = max(1, (ref_date - start_d).days) if ref_date >= start_d else 0

    # Derive real historical completion rate from saved project snapshots when available (else None -> imputer)
    hist_rate: Optional[float] = None
    prior_count = 0
    if snapshots:
        prior_count = len(snapshots)
        prog_vals = [float(s["actual_progress"]) / 100.0 for s in snapshots if s.get("actual_progress") is not None]
        if prog_vals:
            hist_rate = round(sum(prog_vals) / len(prog_vals), 4)

    return {
        "project_id": project["id"],
        "name": project["name"],
        "project_type": project.get("project_type") or "Software Development",
        "project_complexity": project.get("project_complexity") or "Medium",
        "start_date": project.get("start_date"),
        "deadline": project.get("deadline"),
        "planned_duration": planned_duration,
        "elapsed_duration": elapsed_duration if elapsed_duration is not None else 1,
        "budget": project.get("budget"),
        "budget_spent": project.get("budget_spent") or 0.0,
        "resource_utilization": project.get("resource_utilization"),
        "total_tasks": total_tasks,
        "completed_tasks": completed_tasks,
        "in_progress_tasks": in_progress_tasks,
        "pending_tasks": pending_tasks,
        "overdue_tasks": overdue_tasks,
        "total_milestones": total_milestones,
        "completed_milestones": completed_milestones,
        "delayed_milestones": delayed_milestones,
        "historical_completion_rate": hist_rate,
        "board_prior_sprints": prior_count,
    }


def _derive_project_status(
    progress_res: Dict[str, Any],
    risk_res: Dict[str, Any],
    ml_input: Dict[str, Any],
) -> str:
    if (
        ml_input["total_tasks"] > 0
        and ml_input["completed_tasks"] == ml_input["total_tasks"]
        and ml_input["overdue_tasks"] == 0
    ):
        return "Completed"
    if risk_res["risk_category"] == "High" or risk_res["delay_prediction"] == 1:
        return "Delayed" if progress_res["schedule_deviation_pct"] > 12.0 else "At Risk"
    if risk_res["risk_category"] == "Medium":
        return "At Risk"
    return "Active"


def run_and_persist_project_analysis(
    project_id: int,
    db_path: Path = DATABASE_PATH,
) -> Dict[str, Any]:
    """Run Model 1 & Model 2 + Risk Engine, log feature vector for drift monitoring, and persist to DB."""
    project = db.get_project(project_id, db_path=db_path)
    if not project:
        return {"success": False, "error": f"Project #{project_id} not found."}

    tasks = db.get_project_tasks(project_id, db_path=db_path)
    milestones = db.get_project_milestones(project_id, db_path=db_path)
    snapshots = db.get_project_snapshots(project_id, db_path=db_path)
    ml_input = build_ml_input_from_db(project, tasks, milestones, snapshots=snapshots)

    progress_res = predict_project_progress(ml_input)
    if not progress_res.get("success"):
        return progress_res

    risk_res = analyze_project_risk(ml_input)
    if not risk_res.get("success"):
        return risk_res

    eng_row = engineer_project_features(ml_input).iloc[0]
    feature_payload = {
        col: (round(float(eng_row[col]), 4) if eng_row[col] == eng_row[col] else None)
        for col in REAL_MODEL_NUMERIC_FEATURES
        if col in eng_row
    }

    pred_payload = {
        "actual_progress": progress_res["actual_progress"],
        "estimated_progress": progress_res["estimated_progress"],
        "progress_status": progress_res["progress_status"],
        "remaining_work_pct": progress_res["remaining_work_pct"],
        "schedule_deviation_pct": progress_res["schedule_deviation_pct"],
        "expected_completion_date": progress_res["expected_completion_date"],
        "delay_probability": risk_res["delay_probability"],
        "delay_prediction": risk_res["delay_prediction"],
        "decision_threshold": risk_res.get("decision_threshold", 0.35),
        "risk_category": risk_res["risk_category"],
        "model_version": progress_res.get("model_version", "2.0.0"),
        "model_versions": {
            "progress_model": progress_res["model_type"],
            "risk_model": risk_res["model_type"],
        },
        "feature_payload": feature_payload,
    }
    db.save_prediction_record(project_id, pred_payload, db_path=db_path)
    db.save_risk_analysis_record(project_id, risk_res, db_path=db_path)

    new_status = _derive_project_status(progress_res, risk_res, ml_input)
    db.update_project(project_id, {"status": new_status}, db_path=db_path)

    return {
        "success": True,
        "project_id": project_id,
        "ml_input": ml_input,
        "progress": progress_res,
        "risk": risk_res,
        "status": new_status,
    }
