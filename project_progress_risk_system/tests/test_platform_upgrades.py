"""Tests for historical snapshots, slowdown detection, What-If simulator, PDF reports, drift, and deadline overdue logic."""

from datetime import date, timedelta
from pathlib import Path
import pandas as pd

from database import db
from document_processing.data_structuring import process_project_pdf
from ml.monitoring.drift import evaluate_data_drift
from ml.preprocess import count_effective_overdue_tasks
from reporting.pdf_report import generate_project_pdf_report
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from scenario_simulation.simulator import run_what_if_simulation
from services.historical_service import compute_historical_analytics
from services.project_service import get_project_full_detail, save_new_project_with_items


def test_deadline_based_overdue_detection() -> None:
    past = (date.today() - timedelta(days=10)).isoformat()
    future = (date.today() + timedelta(days=10)).isoformat()
    tasks = [
        {"title": "T1", "status": "In Progress", "deadline": past},    # missed deadline -> overdue!
        {"title": "T2", "status": "Completed", "deadline": past},      # completed -> not overdue
        {"title": "T3", "status": "Not Started", "deadline": future},  # future -> not overdue
        {"title": "T4", "status": "Blocked", "deadline": future},      # blocked -> counts as overdue/stalled
    ]
    assert count_effective_overdue_tasks(tasks) == 2


def test_historical_slowdown_simulator_and_pdf_report(tmp_path: Path) -> None:
    test_db = tmp_path / "upgrade_test.db"
    db.init_db(db_path=test_db)

    ok, res = save_new_project_with_items(
        project_data={
            "name": "Core Ledger Modernization",
            "project_manager": "Priya Nair",
            "project_type": "Enterprise ERP",
            "project_complexity": "High",
            "start_date": "2026-06-01",
            "deadline": "2026-12-30",
            "elapsed_duration": 140,
            "budget": 350000.0,
            "budget_spent": 260000.0,
            "resource_utilization": 0.96,
        },
        tasks=[
            {"title": "Schema", "status": "Completed", "deadline": "2026-07-01"},
            {"title": "API Sync", "status": "Overdue", "deadline": "2026-09-15"},
            {"title": "Auth", "status": "Overdue", "deadline": "2026-10-01"},
            {"title": "QA", "status": "Not Started", "deadline": "2026-12-10"},
        ],
        milestones=[
            {"title": "M1", "status": "Completed", "deadline": "2026-07-15"},
            {"title": "M2", "status": "Delayed", "deadline": "2026-10-15"},
        ],
        db_path=test_db,
    )
    assert ok is True
    pid = res["project_id"]

    # Insert 2 additional historical snapshots simulating velocity slowdown + overdue growth
    db.insert_project_snapshot(
        pid,
        {
            "snapshot_date": "2026-09-01",
            "week_label": "Week 2",
            "total_tasks": 4,
            "completed_tasks": 2,
            "overdue_tasks": 1,
            "total_milestones": 2,
            "completed_milestones": 1,
            "delayed_milestones": 0,
            "budget_spent": 210000.0,
            "actual_progress": 50.0,
            "estimated_progress": 48.0,
            "delay_probability": 0.45,
        },
        db_path=test_db,
    )
    db.insert_project_snapshot(
        pid,
        {
            "snapshot_date": "2026-10-01",
            "week_label": "Week 3",
            "total_tasks": 4,
            "completed_tasks": 2,
            "overdue_tasks": 3,
            "total_milestones": 2,
            "completed_milestones": 1,
            "delayed_milestones": 1,
            "budget_spent": 260000.0,
            "actual_progress": 50.0,
            "estimated_progress": 41.0,
            "delay_probability": 0.68,
        },
        db_path=test_db,
    )

    hist = compute_historical_analytics(pid, db_path=test_db)
    assert hist["has_history"] is True
    assert hist["snapshot_count"] == 3
    assert hist["is_slowing_down"] is True

    detail = get_project_full_detail(pid, db_path=test_db)
    assert detail is not None

    # What-If Simulation
    sim = run_what_if_simulation(
        base_project_input=detail["live_metrics"],
        extend_deadline_days=60,
        complete_overdue_tasks=2,
        complete_delayed_milestones=1,
        new_resource_utilization=0.80,
    )
    assert sim["success"] is True
    assert sim["simulated"]["estimated_progress"] >= sim["original"]["estimated_progress"]
    assert sim["simulated"]["delay_probability_pct"] <= sim["original"]["delay_probability_pct"]

    # Automated PDF Report
    pdf_bytes = generate_project_pdf_report(detail, historical_analytics=hist)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1500


def test_drift_monitoring_and_pdf_confidence(tmp_path: Path) -> None:
    # Drift detection against real Jira test cohort
    from config import REAL_JIRA_SPRINT_SNAPSHOTS_PATH

    df = pd.read_parquet(REAL_JIRA_SPRINT_SNAPSHOTS_PATH)
    drift = evaluate_data_drift(df[df["split"] == "test"].head(200))
    assert drift["available"] is True
    assert drift["features_checked"] >= 8

    # PDF dependency & confidence extraction
    pdf_path = tmp_path / "deps.pdf"
    c = canvas.Canvas(str(pdf_path), pagesize=letter)
    for idx, line in enumerate(
        [
            "Project Name: Dependency Extraction Test",
            "Start Date: 2026-06-01",
            "Deadline: 2026-12-01",
            "Total Budget: $150,000",
            "Tasks:",
            "T1 | Database Schema | 2026-07-01 | Completed",
            "T2 | Service Layer (Depends on: T1) | 2026-09-01 | In Progress",
        ]
    ):
        c.drawString(50, 750 - idx * 18, line)
    c.save()

    doc_out = process_project_pdf(pdf_path)
    assert 0.55 <= doc_out.entities.overall_confidence <= 0.85
    assert doc_out.entities.field_confidence["tasks"] >= 0.90
    assert "T1" in doc_out.tasks_df.iloc[1]["dependencies"]
