"""Tests for SQLite schema initialization, CRUD operations, cascading deletes, and service flows."""

from pathlib import Path

from database import db
from services.project_service import (
    get_portfolio_dashboard_summary,
    get_project_full_detail,
    save_new_project_with_items,
    update_project_and_reanalyze,
)


def test_database_crud_and_cascade(tmp_path: Path) -> None:
    test_db = tmp_path / "test_project_risk.db"
    db.init_db(db_path=test_db)

    project_payload = {
        "name": "Payment Core Redesign",
        "description": "Upgrade settlement engine and compliance reporting.",
        "project_manager": "Arjun Mehta",
        "project_type": "Software Development",
        "project_complexity": "High",
        "start_date": "2026-06-01",
        "deadline": "2026-12-31",
        "planned_duration": 213,
        "elapsed_duration": 140,
        "budget": 250000.0,
        "budget_spent": 175000.0,
        "resource_utilization": 0.88,
    }
    tasks = [
        {"title": "Schema design", "description": "Design ledger tables", "deadline": "2026-07-15", "status": "Completed"},
        {"title": "Gateway integration", "description": "Connect payment rail", "deadline": "2026-09-30", "status": "Overdue"},
        {"title": "Load testing", "description": "Verify throughput", "deadline": "2026-11-30", "status": "In Progress"},
    ]
    milestones = [
        {"title": "M1 Architecture", "description": "Signoff", "deadline": "2026-07-20", "status": "Completed"},
        {"title": "M2 Sandbox Go-Live", "description": "Beta rail", "deadline": "2026-10-15", "status": "Delayed"},
    ]

    ok, res = save_new_project_with_items(
        project_data=project_payload,
        tasks=tasks,
        milestones=milestones,
        document_meta={"file_name": "plan.pdf", "file_size_bytes": 4096, "page_count": 3, "is_scanned": False, "warnings": []},
        db_path=test_db,
    )
    assert ok is True
    pid = res["project_id"]
    assert res["analysis"]["success"] is True

    detail = get_project_full_detail(pid, db_path=test_db)
    assert detail is not None
    assert detail["project"]["name"] == "Payment Core Redesign"
    assert len(detail["tasks"]) == 3
    assert len(detail["milestones"]) == 2
    assert len(detail["documents"]) == 1
    assert detail["prediction"] is not None
    assert detail["risk_analysis"] is not None

    # Update tasks and verify re-analysis updates predictions
    updated_tasks = [
        {"title": "Schema design", "description": "Design ledger tables", "deadline": "2026-07-15", "status": "Completed"},
        {"title": "Gateway integration", "description": "Connect payment rail", "deadline": "2026-09-30", "status": "Completed"},
        {"title": "Load testing", "description": "Verify throughput", "deadline": "2026-11-30", "status": "Completed"},
    ]
    ok_up, res_up = update_project_and_reanalyze(pid, tasks=updated_tasks, db_path=test_db)
    assert ok_up is True
    assert res_up["analysis"]["progress"]["actual_progress"] == 100.0

    # Portfolio summary check
    summary = get_portfolio_dashboard_summary(db_path=test_db)
    assert summary["total_projects"] == 1
    assert summary["total_tasks"] == 3

    # Cascade delete check
    assert db.delete_project(pid, db_path=test_db) is True
    assert db.get_project(pid, db_path=test_db) is None
    assert db.get_project_tasks(pid, db_path=test_db) == []
    assert db.get_project_milestones(pid, db_path=test_db) == []
    assert db.get_latest_prediction(pid, db_path=test_db) is None
