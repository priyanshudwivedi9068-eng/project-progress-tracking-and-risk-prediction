"""Project management service providing CRUD, task/milestone updates, and portfolio KPIs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config import DATABASE_PATH
from database import db
from services.historical_service import record_snapshot_from_current_state
from services.prediction_service import build_ml_input_from_db, run_and_persist_project_analysis
from utils.helpers import compute_duration_days, safe_divide
from utils.validators import validate_project_payload


def save_new_project_with_items(
    project_data: Dict[str, Any],
    tasks: List[Dict[str, Any]],
    milestones: List[Dict[str, Any]],
    document_meta: Optional[Dict[str, Any]] = None,
    db_path: Path = DATABASE_PATH,
) -> Tuple[bool, Dict[str, Any]]:
    """Validate and store a new project, its tasks/milestones, doc metadata, and initial ML analysis."""
    db.init_db(db_path=db_path)

    is_valid, errors = validate_project_payload(project_data)
    if not is_valid:
        return False, {"errors": errors}

    if project_data.get("planned_duration") is None:
        project_data["planned_duration"] = compute_duration_days(
            project_data.get("start_date"), project_data.get("deadline")
        )

    project_id = db.create_project(project_data, db_path=db_path)
    db.replace_project_tasks(project_id, tasks, db_path=db_path)
    db.replace_project_milestones(project_id, milestones, db_path=db_path)

    if document_meta:
        db.insert_document_metadata(
            project_id=project_id,
            file_name=document_meta.get("file_name", "uploaded.pdf"),
            file_size_bytes=int(document_meta.get("file_size_bytes", 0)),
            page_count=int(document_meta.get("page_count", 0)),
            is_scanned=bool(document_meta.get("is_scanned", False)),
            warnings=list(document_meta.get("warnings", [])),
            extraction_confidence=float(document_meta.get("extraction_confidence", 1.0)),
            uploaded_by=document_meta.get("uploaded_by"),
            db_path=db_path,
        )

    analysis = run_and_persist_project_analysis(project_id, db_path=db_path)
    if analysis.get("success"):
        record_snapshot_from_current_state(project_id, week_label="Week 1 (Initial)", db_path=db_path)
    return True, {"project_id": project_id, "analysis": analysis}


def update_project_and_reanalyze(
    project_id: int,
    project_updates: Optional[Dict[str, Any]] = None,
    tasks: Optional[List[Dict[str, Any]]] = None,
    milestones: Optional[List[Dict[str, Any]]] = None,
    db_path: Path = DATABASE_PATH,
) -> Tuple[bool, Dict[str, Any]]:
    """Update project fields, tasks, or milestones and refresh ML predictions."""
    existing = db.get_project(project_id, db_path=db_path)
    if not existing:
        return False, {"errors": [f"Project #{project_id} not found."]}

    if project_updates:
        merged = {**existing, **project_updates}
        is_valid, errors = validate_project_payload(merged)
        if not is_valid:
            return False, {"errors": errors}
        if "start_date" in project_updates or "deadline" in project_updates:
            computed_dur = compute_duration_days(merged.get("start_date"), merged.get("deadline"))
            if computed_dur is not None:
                project_updates["planned_duration"] = computed_dur
        db.update_project(project_id, project_updates, db_path=db_path)

    if tasks is not None:
        db.replace_project_tasks(project_id, tasks, db_path=db_path)
    if milestones is not None:
        db.replace_project_milestones(project_id, milestones, db_path=db_path)

    analysis = run_and_persist_project_analysis(project_id, db_path=db_path)
    return True, {"project_id": project_id, "analysis": analysis}


def get_project_full_detail(project_id: int, db_path: Path = DATABASE_PATH) -> Optional[Dict[str, Any]]:
    """Load complete project bundle: metadata, tasks, milestones, snapshots, docs, prediction & risk."""
    db.init_db(db_path=db_path)
    project = db.get_project(project_id, db_path=db_path)
    if not project:
        return None
    tasks = db.get_project_tasks(project_id, db_path=db_path)
    milestones = db.get_project_milestones(project_id, db_path=db_path)
    snapshots = db.get_project_snapshots(project_id, db_path=db_path)
    documents = db.get_project_documents(project_id, db_path=db_path)
    prediction = db.get_latest_prediction(project_id, db_path=db_path)
    risk_analysis = db.get_latest_risk_analysis(project_id, db_path=db_path)
    live_metrics = build_ml_input_from_db(project, tasks, milestones, snapshots=snapshots)

    return {
        "project": project,
        "tasks": tasks,
        "milestones": milestones,
        "snapshots": snapshots,
        "documents": documents,
        "prediction": prediction,
        "risk_analysis": risk_analysis,
        "live_metrics": live_metrics,
    }


def get_portfolio_dashboard_summary(db_path: Path = DATABASE_PATH) -> Dict[str, Any]:
    """Compute real-time portfolio KPIs and chart records from SQLite."""
    db.init_db(db_path=db_path)
    projects = db.list_projects(db_path=db_path)

    enriched_rows: List[Dict[str, Any]] = []
    total_budget = 0.0
    total_spent = 0.0
    total_tasks_all = 0
    completed_tasks_all = 0
    at_risk_count = 0
    delayed_count = 0
    progress_values: List[float] = []

    for proj in projects:
        pid = proj["id"]
        tasks = db.get_project_tasks(pid, db_path=db_path)
        milestones = db.get_project_milestones(pid, db_path=db_path)
        pred = db.get_latest_prediction(pid, db_path=db_path)
        risk = db.get_latest_risk_analysis(pid, db_path=db_path)

        t_total = len(tasks)
        t_comp = sum(1 for t in tasks if t["status"] == "Completed")
        t_over = sum(1 for t in tasks if t["status"] == "Overdue")
        total_tasks_all += t_total
        completed_tasks_all += t_comp

        b = float(proj.get("budget") or 0.0)
        s = float(proj.get("budget_spent") or 0.0)
        total_budget += b
        total_spent += s

        est_prog = float(pred["estimated_progress"]) if pred else round(safe_divide(t_comp, t_total, 0.0) * 100.0, 1)
        act_prog = float(pred["actual_progress"]) if pred else round(safe_divide(t_comp, t_total, 0.0) * 100.0, 1)
        progress_values.append(est_prog)

        risk_cat = risk["risk_category"] if risk else (pred["risk_category"] if pred else "Low")
        delay_prob = float(risk["delay_probability"]) if risk else (float(pred["delay_probability"]) if pred else 0.0)
        risk_score = float(risk["overall_risk_score"]) if risk else 0.0

        if risk_cat in ("Medium", "High") or proj["status"] in ("At Risk", "Delayed"):
            at_risk_count += 1
        if proj["status"] == "Delayed" or (pred and pred["delay_prediction"] == 1):
            delayed_count += 1

        enriched_rows.append(
            {
                "id": pid,
                "name": proj["name"],
                "project_manager": proj.get("project_manager") or "Unassigned",
                "project_type": proj.get("project_type"),
                "project_complexity": proj.get("project_complexity"),
                "status": proj["status"],
                "actual_progress": round(act_prog, 1),
                "estimated_progress": round(est_prog, 1),
                "risk_category": risk_cat,
                "delay_probability": round(delay_prob * 100.0, 1),
                "overall_risk_score": round(risk_score, 1),
                "budget": b,
                "budget_spent": s,
                "budget_utilization_pct": round(safe_divide(s, b, 0.0) * 100.0, 1),
                "total_tasks": t_total,
                "completed_tasks": t_comp,
                "overdue_tasks": t_over,
                "total_milestones": len(milestones),
                "deadline": proj.get("deadline") or "N/A",
                "updated_at": proj.get("updated_at"),
            }
        )

    return {
        "total_projects": len(projects),
        "avg_progress": round(sum(progress_values) / len(progress_values), 1) if progress_values else 0.0,
        "at_risk_projects": at_risk_count,
        "delayed_projects": delayed_count,
        "overall_budget_utilization": round(safe_divide(total_spent, total_budget, 0.0) * 100.0, 1),
        "total_budget": round(total_budget, 2),
        "total_spent": round(total_spent, 2),
        "total_tasks": total_tasks_all,
        "completed_tasks": completed_tasks_all,
        "task_completion_pct": round(safe_divide(completed_tasks_all, total_tasks_all, 0.0) * 100.0, 1),
        "projects": enriched_rows,
    }
