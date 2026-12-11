"""Tests for the PDF extraction and NLP document intelligence pipeline."""

from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from document_processing.data_structuring import process_project_pdf


def _build_pdf_bytes(tmp_path: Path, filename: str, lines: list[str]) -> Path:
    pdf_path = tmp_path / filename
    c = canvas.Canvas(str(pdf_path), pagesize=letter)
    y = 750
    for line in lines:
        c.drawString(50, y, line)
        y -= 18
        if y < 60:
            c.showPage()
            y = 750
    c.save()
    return pdf_path


def test_full_pdf_extraction(tmp_path: Path) -> None:
    lines = [
        "Project Name: Cloud ERP Modernization Initiative",
        "Project Manager: Elena Vance",
        "Project Type: Enterprise ERP",
        "Project Complexity: High",
        "Start Date: 2026-06-01",
        "Deadline: 2026-12-30",
        "Total Budget: $450,000",
        "Budget Spent: $310,000",
        "Resource Utilization: 92%",
        "",
        "Executive Summary:",
        "Modernizing legacy ERP modules into cloud-native microservices with automated reporting.",
        "",
        "Tasks:",
        "T1 | Requirements & Architecture Signoff | 2026-07-01 | Completed",
        "T2 | Core Database Schema Migration | 2026-08-15 | Completed",
        "T3 | Finance API Integration | 2026-10-01 | Overdue",
        "T4 | Inventory Sync Worker | 2026-11-01 | In Progress",
        "T5 | Security Penetration Testing | 2026-12-05 | Not Started",
        "",
        "Milestones:",
        "M1 | Phase 1 Architecture Gate | 2026-07-15 | Completed",
        "M2 | Beta Integration Release | 2026-10-15 | Delayed",
        "M3 | Production Go-Live | 2026-12-20 | Pending",
    ]
    pdf_path = _build_pdf_bytes(tmp_path, "erp_report.pdf", lines)
    res = process_project_pdf(pdf_path)

    assert res.pdf_result.is_valid is True
    assert res.project_summary["name"] == "Cloud ERP Modernization Initiative"
    assert res.project_summary["project_manager"] == "Elena Vance"
    assert res.project_summary["project_type"] == "Enterprise ERP"
    assert res.project_summary["project_complexity"] == "High"
    assert res.project_summary["start_date"] == "2026-06-01"
    assert res.project_summary["deadline"] == "2026-12-30"
    assert res.project_summary["budget"] == 450000.0
    assert res.project_summary["budget_spent"] == 310000.0
    assert res.project_summary["resource_utilization"] == 0.92
    assert res.project_summary["total_tasks"] == 5
    assert res.project_summary["completed_tasks"] == 2
    assert res.project_summary["overdue_tasks"] == 1
    assert res.tasks_df["status"].tolist() == [
        "Completed",
        "Completed",
        "Overdue",
        "In Progress",
        "Not Started",
    ]
    assert res.project_summary["total_milestones"] == 3
    assert res.project_summary["completed_milestones"] == 1
    assert res.project_summary["delayed_milestones"] == 1
    assert res.warnings == []


def test_missing_fields_generate_warnings(tmp_path: Path) -> None:
    pdf_path = _build_pdf_bytes(
        tmp_path,
        "partial.pdf",
        ["Project Name: Minimal Prototype", "Description: Brief scope note without budget or schedule."],
    )
    res = process_project_pdf(pdf_path)
    assert res.pdf_result.is_valid is True
    assert res.project_summary["budget"] is None
    assert res.project_summary["deadline"] is None
    assert len(res.warnings) >= 3


def test_empty_and_invalid_pdfs() -> None:
    empty_res = process_project_pdf(b"")
    assert empty_res.pdf_result.is_valid is False
    assert empty_res.warnings

    corrupt_res = process_project_pdf(b"%PDF-1.4 corrupted garbage")
    assert corrupt_res.pdf_result.is_valid is False
    assert corrupt_res.warnings
