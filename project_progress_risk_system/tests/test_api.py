"""End-to-end FastAPI integration tests: auth, RBAC, projects, extraction, simulation, snapshots, PDF reports."""

from pathlib import Path
import uuid
from fastapi.testclient import TestClient
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from backend.main import app, ensure_default_admin
from config import DATABASE_PATH
from database import db


def _reset_test_db() -> TestClient:
    db.init_db(db_path=DATABASE_PATH)
    ensure_default_admin()
    return TestClient(app)


def test_auth_rbac_project_lifecycle_and_analytics(tmp_path: Path) -> None:
    client = _reset_test_db()

    # 1. Health check
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    # 2. Unauthenticated access rejected
    assert client.get("/api/v1/projects").status_code == 401

    # 3. Register a Viewer and a Project Manager with unique run IDs
    run_id = uuid.uuid4().hex[:8]
    r_view = client.post(
        "/api/v1/auth/register",
        json={"email": f"viewer_{run_id}@example.com", "full_name": "Viewer User", "password": "Password123", "role": "Viewer"},
    )
    assert r_view.status_code == 201
    viewer_token = r_view.json()["access_token"]

    r_pm = client.post(
        "/api/v1/auth/register",
        json={"email": f"pm_{run_id}@example.com", "full_name": "PM User", "password": "Password123", "role": "Project Manager"},
    )
    assert r_pm.status_code == 201
    pm_token = r_pm.json()["access_token"]
    pm_headers = {"Authorization": f"Bearer {pm_token}"}
    viewer_headers = {"Authorization": f"Bearer {viewer_token}"}

    # 4. RBAC blocks Viewer from creating projects
    create_payload = {
        "name": "API Upgrade Program",
        "description": "Zero-downtime gateway upgrade.",
        "project_manager": "PM User",
        "project_type": "Software Development",
        "project_complexity": "High",
        "start_date": "2026-08-01",
        "deadline": "2026-12-30",
        "elapsed_duration": 100,
        "budget": 200000.0,
        "budget_spent": 140000.0,
        "resource_utilization": 0.92,
        "tasks": [
            {"title": "Auth Design", "status": "Completed", "deadline": "2026-09-01"},
            {"title": "Rate Limiter", "status": "Overdue", "deadline": "2026-10-15"},
            {"title": "Canary Rollout", "status": "In Progress", "deadline": "2026-12-15"},
        ],
        "milestones": [
            {"title": "M1 Spec", "status": "Completed", "deadline": "2026-09-10"},
            {"title": "M2 Staging", "status": "Delayed", "deadline": "2026-11-01"},
        ],
    }
    assert client.post("/api/v1/projects", json=create_payload, headers=viewer_headers).status_code == 403

    # 5. PM creates project
    r_create = client.post("/api/v1/projects", json=create_payload, headers=pm_headers)
    assert r_create.status_code == 201
    pid = r_create.json()["project_id"]

    # 6. Historical snapshot & analytics
    r_snap = client.post(
        f"/api/v1/projects/{pid}/snapshots",
        json={"week_label": "Week 2", "notes": "Updated status"},
        headers=pm_headers,
    )
    assert r_snap.status_code == 200
    assert r_snap.json()["history"]["snapshot_count"] >= 2

    # 7. What-If Simulation
    r_sim = client.post(
        f"/api/v1/projects/{pid}/simulate",
        json={"extend_deadline_days": 45, "complete_overdue_tasks": 1, "new_resource_utilization": 0.80},
        headers=pm_headers,
    )
    assert r_sim.status_code == 200
    sim_data = r_sim.json()
    assert sim_data["success"] is True
    assert len(sim_data["assumptions_changed"]) == 3
    assert "hypothetical" in sim_data["disclaimer"].lower()

    # 8. Downloadable PDF Report
    r_pdf = client.get(f"/api/v1/projects/{pid}/report/pdf", headers=pm_headers)
    assert r_pdf.status_code == 200
    assert r_pdf.headers["content-type"] == "application/pdf"
    assert r_pdf.content.startswith(b"%PDF")

    # 9. Document Extraction API
    pdf_file = tmp_path / "sample.pdf"
    c = canvas.Canvas(str(pdf_file), pagesize=letter)
    c.drawString(50, 750, "Project Name: API Test Upload")
    c.drawString(50, 730, "Total Budget: $120,000")
    c.drawString(50, 710, "Tasks:")
    c.drawString(50, 690, "T1 | Build endpoint | 2026-11-01 | Completed")
    c.save()

    with open(pdf_file, "rb") as fh:
        r_ext = client.post("/api/v1/documents/extract", files={"file": ("sample.pdf", fh, "application/pdf")}, headers=pm_headers)
    assert r_ext.status_code == 200
    assert r_ext.json()["extraction_confidence"] > 0.0

    # 10. Clean up test project
    assert client.delete(f"/api/v1/projects/{pid}", headers=pm_headers).status_code == 200
