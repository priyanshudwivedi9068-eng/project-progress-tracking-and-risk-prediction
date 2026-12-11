"""Generate realistic sample project PDF documents for evaluation and demonstration."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from config import RAW_DATA_DIR
from services.document_service import extract_document_for_review, save_reviewed_document_project


SAMPLE_SPECS: List[Dict[str, object]] = [
    {
        "filename": "sample_cloud_erp_report.pdf",
        "lines": [
            "Project Name: Cloud ERP Modernization Initiative",
            "Project Manager: Elena Vance",
            "Project Type: Enterprise ERP",
            "Project Complexity: High",
            "Start Date: 2026-06-01",
            "Deadline: 2026-12-30",
            "Total Budget: $450,000",
            "Budget Spent: $345,000",
            "Resource Utilization: 96%",
            "",
            "Executive Summary:",
            "Modernizing legacy ERP modules into cloud-native microservices with real-time financial reporting.",
            "",
            "Tasks:",
            "T1 | Requirements & Architecture Signoff | 2026-07-01 | Completed",
            "T2 | Core Database Schema Migration | 2026-08-15 | Completed",
            "T3 | Finance API Integration | 2026-10-01 | Overdue",
            "T4 | Inventory Sync Worker | 2026-10-20 | Overdue",
            "T5 | Automated Reconciliation Service | 2026-11-15 | In Progress",
            "T6 | Security Penetration Testing | 2026-12-10 | Not Started",
            "",
            "Milestones:",
            "M1 | Phase 1 Architecture Gate | 2026-07-15 | Completed",
            "M2 | Beta Integration Release | 2026-10-15 | Delayed",
            "M3 | Production Go-Live | 2026-12-20 | Pending",
        ],
    },
    {
        "filename": "sample_mobile_banking_plan.pdf",
        "lines": [
            "Project Name: NextGen Mobile Banking App",
            "Project Manager: Marcus Chen",
            "Project Type: Mobile Application",
            "Project Complexity: Medium",
            "Start Date: 2026-08-01",
            "Deadline: 2027-02-15",
            "Total Budget: $280,000",
            "Budget Spent: $135,000",
            "Resource Utilization: 78%",
            "",
            "Executive Summary:",
            "Delivering biometric authentication, instant transfers, and card controls on iOS and Android.",
            "",
            "Tasks:",
            "T1 | UX Wireframes & Design System | 2026-08-25 | Completed",
            "T2 | Biometric Auth SDK Integration | 2026-09-20 | Completed",
            "T3 | Peer-to-Peer Transfer API | 2026-10-30 | Completed",
            "T4 | Push Notification Engine | 2026-12-15 | In Progress",
            "T5 | App Store Compliance Review | 2027-01-25 | Not Started",
            "",
            "Milestones:",
            "M1 | Design Freeze | 2026-08-30 | Completed",
            "M2 | Core Banking Alpha | 2026-11-05 | Completed",
            "M3 | Public Beta Launch | 2027-01-15 | Pending",
        ],
    },
    {
        "filename": "sample_ai_analytics_status.pdf",
        "lines": [
            "Project Name: Enterprise Data & AI Forecasting Hub",
            "Project Manager: Priya Nair",
            "Project Type: Data & AI Platform",
            "Project Complexity: Critical",
            "Start Date: 2026-07-10",
            "Deadline: 2027-01-20",
            "Total Budget: $620,000",
            "Budget Spent: $440,000",
            "Resource Utilization: 89%",
            "",
            "Executive Summary:",
            "Building a unified lakehouse and ML forecasting platform for multi-region supply chain telemetry.",
            "",
            "Tasks:",
            "T1 | Ingestion Pipeline Setup | 2026-08-20 | Completed",
            "T2 | Feature Store Architecture | 2026-09-25 | Completed",
            "T3 | Demand Model Training | 2026-11-05 | Overdue",
            "T4 | Drift Monitoring Dashboard | 2026-12-01 | In Progress",
            "T5 | Executive KPI Portal | 2026-12-28 | Not Started",
            "",
            "Milestones:",
            "M1 | Lakehouse Readiness | 2026-09-01 | Completed",
            "M2 | Model Validation Gate | 2026-11-15 | Delayed",
            "M3 | Enterprise Rollout | 2027-01-10 | Pending",
        ],
    },
]


def ensure_sample_pdf_files() -> List[Path]:
    """Create sample project PDF files inside `data/raw/` if missing."""
    created: List[Path] = []
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for spec in SAMPLE_SPECS:
        out_path = RAW_DATA_DIR / str(spec["filename"])
        if not out_path.exists():
            c = canvas.Canvas(str(out_path), pagesize=letter)
            y = 750
            for line in spec["lines"]:  # type: ignore[attr-defined]
                c.drawString(50, y, str(line))
                y -= 18
                if y < 60:
                    c.showPage()
                    y = 750
            c.save()
        created.append(out_path)
    return created


def seed_projects_from_sample_pdfs() -> int:
    """Ingest sample project PDFs through the real PDF+NLP+ML+SQLite pipeline."""
    paths = ensure_sample_pdf_files()
    count = 0
    for pdf_path in paths:
        doc_out = extract_document_for_review(pdf_path)
        tasks = doc_out.tasks_df.to_dict(orient="records")
        milestones = doc_out.milestones_df.to_dict(orient="records")
        ok, _ = save_reviewed_document_project(
            project_data=doc_out.project_summary,
            tasks=tasks,
            milestones=milestones,
            file_name=pdf_path.name,
            file_size_bytes=pdf_path.stat().st_size,
            page_count=doc_out.pdf_result.page_count,
            is_scanned=doc_out.pdf_result.is_scanned_suspected,
            warnings=doc_out.warnings,
        )
        if ok:
            count += 1
    return count
