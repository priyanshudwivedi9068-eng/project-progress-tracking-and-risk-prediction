"""Generate 10 diverse realistic sample project PDF documents for testing and demonstration."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from config import RAW_DATA_DIR
from services.document_service import extract_document_for_review, save_reviewed_document_project


SAMPLE_PDF_DIR = RAW_DATA_DIR / "sample_pdfs"

SAMPLE_SPECS: List[Dict[str, Any]] = [
    {
        "filename": "sample_01_cloud_erp_high_risk.pdf",
        "expected_risk": "High",
        "lines": [
            "Project Name: Cloud ERP Modernization Initiative",
            "Project Manager: Elena Vance",
            "Project Type: Enterprise ERP",
            "Project Complexity: Critical",
            "Start Date: 2026-06-01",
            "Deadline: 2026-12-20",
            "Total Budget: $450,000",
            "Budget Spent: $410,000",
            "Resource Utilization: 98%",
            "",
            "Executive Summary:",
            "Modernizing legacy ERP modules into cloud-native microservices with automated ledger reconciliation.",
            "",
            "Tasks:",
            "T1 | Requirements & Architecture Signoff | 2026-07-01 | Completed",
            "T2 | Core Database Schema Migration | 2026-08-15 | Completed",
            "T3 | Finance API Integration (Depends on: T2) | 2026-09-20 | Overdue",
            "T4 | Inventory Sync Worker | 2026-10-10 | Overdue",
            "T5 | Automated Tax Engine | 2026-10-30 | Overdue",
            "T6 | Security Penetration Testing | 2026-12-05 | In Progress",
            "T7 | Cutover Dress Rehearsal | 2026-12-15 | Not Started",
            "",
            "Milestones:",
            "M1 | Phase 1 Architecture Gate | 2026-07-15 | Completed",
            "M2 | Beta Integration Release | 2026-10-15 | Delayed",
            "M3 | Production Go-Live | 2026-12-18 | Pending",
        ],
    },
    {
        "filename": "sample_02_mobile_banking_low_risk.pdf",
        "expected_risk": "Low",
        "lines": [
            "Project Name: NextGen Mobile Banking App",
            "Project Manager: Marcus Chen",
            "Project Type: Mobile Application",
            "Project Complexity: Low",
            "Start Date: 2026-10-01",
            "Deadline: 2027-03-30",
            "Total Budget: $280,000",
            "Budget Spent: $115,000",
            "Resource Utilization: 76%",
            "",
            "Executive Summary:",
            "Delivering biometric authentication, instant transfers, and card controls on iOS and Android.",
            "",
            "Tasks:",
            "T1 | UX Wireframes & Design System | 2026-10-20 | Completed",
            "T2 | Biometric Auth SDK Integration | 2026-11-10 | Completed",
            "T3 | Peer-to-Peer Transfer API | 2026-11-28 | Completed",
            "T4 | Card Freeze Controls | 2026-12-10 | Completed",
            "T5 | Push Notification Engine | 2027-01-20 | In Progress",
            "T6 | App Store Compliance Review | 2027-02-28 | Not Started",
            "",
            "Milestones:",
            "M1 | Design Freeze | 2026-10-25 | Completed",
            "M2 | Core Banking Alpha | 2026-12-05 | Completed",
            "M3 | Public Beta Launch | 2027-02-15 | Pending",
        ],
    },
    {
        "filename": "sample_03_ai_forecasting_high_risk.pdf",
        "expected_risk": "High",
        "lines": [
            "Project Name: Enterprise Data & AI Forecasting Hub",
            "Project Manager: Priya Nair",
            "Project Type: Data & AI Platform",
            "Project Complexity: Critical",
            "Start Date: 2026-07-01",
            "Deadline: 2026-12-28",
            "Total Budget: $620,000",
            "Budget Spent: $575,000",
            "Resource Utilization: 104%",
            "",
            "Executive Summary:",
            "Building a unified lakehouse and ML forecasting platform for multi-region supply chain telemetry.",
            "",
            "Tasks:",
            "T1 | Ingestion Pipeline Setup | 2026-08-10 | Completed",
            "T2 | Feature Store Architecture (Depends on: T1) | 2026-09-20 | Overdue",
            "T3 | Demand Model Training | 2026-10-15 | Overdue",
            "T4 | Drift Monitoring Dashboard | 2026-11-15 | Overdue",
            "T5 | Executive KPI Portal | 2026-12-10 | In Progress",
            "T6 | Production Load Validation | 2026-12-22 | Not Started",
            "",
            "Milestones:",
            "M1 | Lakehouse Readiness | 2026-08-25 | Completed",
            "M2 | Model Validation Gate | 2026-11-01 | Delayed",
            "M3 | Enterprise Rollout | 2026-12-25 | Pending",
        ],
    },
    {
        "filename": "sample_04_kubernetes_migration_medium_risk.pdf",
        "expected_risk": "Medium",
        "lines": [
            "Project Name: Multi-Region Kubernetes Migration",
            "Project Manager: David Park",
            "Project Type: Infrastructure & Cloud",
            "Project Complexity: High",
            "Start Date: 2026-09-01",
            "Deadline: 2027-02-15",
            "Total Budget: $340,000",
            "Budget Spent: $210,000",
            "Resource Utilization: 86%",
            "",
            "Executive Summary:",
            "Migrating stateful billing workloads onto managed multi-AZ Kubernetes clusters with automated failover.",
            "",
            "Tasks:",
            "T1 | VPC & Network Peering | 2026-09-25 | Completed",
            "T2 | Terraform EKS Modules | 2026-10-20 | Completed",
            "T3 | Observability Stack Setup | 2026-11-30 | Completed",
            "T4 | Stateful DB Operator Cutover | 2026-12-05 | Overdue",
            "T5 | Chaos Failover Drills | 2027-01-15 | In Progress",
            "T6 | Production DNS Cutover | 2027-02-05 | Not Started",
            "",
            "Milestones:",
            "M1 | Infrastructure Provisioned | 2026-10-25 | Completed",
            "M2 | Staging Parity Verified | 2026-12-10 | Delayed",
            "M3 | Multi-Region Go-Live | 2027-02-12 | Pending",
        ],
    },
    {
        "filename": "sample_05_zero_trust_iam_low_risk.pdf",
        "expected_risk": "Low",
        "lines": [
            "Project Name: Zero Trust IAM Modernization",
            "Project Manager: Sofia Alvarez",
            "Project Type: Cybersecurity",
            "Project Complexity: Medium",
            "Start Date: 2026-10-15",
            "Deadline: 2027-04-01",
            "Total Budget: $210,000",
            "Budget Spent: $78,000",
            "Resource Utilization: 74%",
            "",
            "Executive Summary:",
            "Deploying hardware-backed FIDO2 MFA and conditional access policies across corporate SSO.",
            "",
            "Tasks:",
            "T1 | Identity Provider Inventory | 2026-11-01 | Completed",
            "T2 | SSO SAML Federation | 2026-11-20 | Completed",
            "T3 | FIDO2 Hardware Key Pilot | 2026-12-08 | Completed",
            "T4 | Conditional Access Policy Engine | 2027-01-25 | In Progress",
            "T5 | SOC Alert Webhook Integration | 2027-02-20 | Not Started",
            "",
            "Milestones:",
            "M1 | SSO Baseline Complete | 2026-11-25 | Completed",
            "M2 | Enterprise MFA Enforcement | 2027-03-01 | Pending",
        ],
    },
    {
        "filename": "sample_06_ecommerce_checkout_medium_risk.pdf",
        "expected_risk": "Medium",
        "lines": [
            "Project Name: Global Checkout & Tax Engine Redesign",
            "Project Manager: Liam O'Connor",
            "Project Type: Software Development",
            "Project Complexity: Medium",
            "Start Date: 2026-09-10",
            "Deadline: 2027-01-30",
            "Total Budget: $195,000",
            "Budget Spent: $132,000",
            "Resource Utilization: 88%",
            "",
            "Executive Summary:",
            "Rebuilding international checkout flows with localized payment methods and real-time VAT calculation.",
            "",
            "Tasks:",
            "T1 | Payment Provider Abstraction | 2026-10-05 | Completed",
            "T2 | Tax Webhook Integration | 2026-11-01 | Completed",
            "T3 | Cart Currency Conversion | 2026-11-28 | Completed",
            "T4 | Fraud Scoring Middleware | 2026-12-08 | Overdue",
            "T5 | Checkout UI Accessibility Audit | 2027-01-12 | In Progress",
            "T6 | Load Testing at 5k RPS | 2027-01-24 | Not Started",
            "",
            "Milestones:",
            "M1 | Payment Gateway Alpha | 2026-11-10 | Completed",
            "M2 | Regional Compliance Signoff | 2027-01-15 | In Progress",
        ],
    },
    {
        "filename": "sample_07_healthcare_ehr_portal_high_risk.pdf",
        "expected_risk": "High",
        "lines": [
            "Project Name: Patient EHR Interoperability Portal",
            "Project Manager: Dr. Hannah Kim",
            "Project Type: Enterprise ERP",
            "Project Complexity: Critical",
            "Start Date: 2026-05-15",
            "Deadline: 2026-12-18",
            "Total Budget: $780,000",
            "Budget Spent: $795,000",
            "Resource Utilization: 108%",
            "",
            "Executive Summary:",
            "Implementing HL7 FHIR R4 patient record exchange across 14 regional hospital clinics.",
            "",
            "Tasks:",
            "T1 | FHIR Resource Mapping | 2026-07-01 | Completed",
            "T2 | HIPAA Consent Workflow | 2026-08-20 | Overdue",
            "T3 | Lab Result Streaming API | 2026-09-30 | Overdue",
            "T4 | Clinic SSO Provisioning | 2026-10-25 | Overdue",
            "T5 | Audit Trail Archival | 2026-11-20 | Blocked",
            "T6 | End-to-End UAT Signoff | 2026-12-12 | Not Started",
            "",
            "Milestones:",
            "M1 | Data Schema Freeze | 2026-07-10 | Completed",
            "M2 | Security & HIPAA Audit Gate | 2026-10-15 | Delayed",
            "M3 | Hospital Network Launch | 2026-12-16 | Delayed",
        ],
    },
    {
        "filename": "sample_08_iot_telemetry_pipeline_low_risk.pdf",
        "expected_risk": "Low",
        "lines": [
            "Project Name: Fleet IoT Telemetry Streaming Pipeline",
            "Project Manager: Vikram Patel",
            "Project Type: Data & AI Platform",
            "Project Complexity: Medium",
            "Start Date: 2026-10-10",
            "Deadline: 2027-04-15",
            "Total Budget: $260,000",
            "Budget Spent: $95,000",
            "Resource Utilization: 75%",
            "",
            "Executive Summary:",
            "Real-time Kafka and ClickHouse ingestion pipeline for 50,000 connected logistics sensors.",
            "",
            "Tasks:",
            "- MQTT Broker Cluster Setup (2026-11-01) [Completed]",
            "- Schema Registry & Avro Contracts (Depends on: MQTT Broker Cluster Setup) (2026-11-18) [Completed]",
            "- ClickHouse Partitioning & Retention (2026-12-05) [Completed]",
            "- Anomaly Alerting Consumers (2027-01-25) [In Progress]",
            "- Fleet Operator Grafana Dashboards (2027-03-10) [Not Started]",
            "",
            "Milestones:",
            "M1 | Ingestion Throughput Benchmark | 2026-11-25 | Completed",
            "M2 | Production Fleet Onboarding | 2027-03-30 | Pending",
        ],
    },
    {
        "filename": "sample_09_soc2_compliance_audit_medium_risk.pdf",
        "expected_risk": "Medium",
        "lines": [
            "Project Name: SOC 2 Type II Automation Readiness",
            "Project Manager: Rachel Green",
            "Project Type: Cybersecurity",
            "Project Complexity: Medium",
            "Start Date: 2026-08-15",
            "Deadline: 2027-01-15",
            "Total Budget: $145,000",
            "Budget Spent: $105,000",
            "Resource Utilization: 89%",
            "",
            "Executive Summary:",
            "Automating continuous evidence collection, access reviews, and vulnerability remediation SLAs.",
            "",
            "Tasks:",
            "T1 | Control Matrix Mapping | 2026-09-10 | Completed",
            "T2 | Automated IAM Evidence Sync | 2026-10-20 | Completed",
            "T3 | Endpoint MDM Compliance | 2026-11-25 | Completed",
            "T4 | Vendor Risk Questionnaires | 2026-12-08 | Overdue",
            "T5 | External Auditor Sampling | 2027-01-05 | In Progress",
            "",
            "Milestones:",
            "M1 | Gap Remediation Complete | 2026-11-15 | Completed",
            "M2 | Auditor Fieldwork Closure | 2027-01-10 | Pending",
        ],
    },
    {
        "filename": "sample_10_microservices_gateway_low_risk.pdf",
        "expected_risk": "Low",
        "lines": [
            "Project Name: API Gateway & Rate-Limiting Platform",
            "Project Manager: Noah Brooks",
            "Project Type: Software Development",
            "Project Complexity: Low",
            "Start Date: 2026-10-20",
            "Deadline: 2027-03-20",
            "Total Budget: $175,000",
            "Budget Spent: $64,000",
            "Resource Utilization: 72%",
            "",
            "Executive Summary:",
            "Consolidating legacy reverse proxies into a unified Envoy-based API gateway with JWT introspection.",
            "",
            "Tasks:",
            "T1 | Envoy Proxy Helm Chart | 2026-11-05 | Completed",
            "T2 | Redis Token Bucket Limiter | 2026-11-24 | Completed",
            "T3 | Mutual TLS Service Mesh | 2026-12-09 | Completed",
            "T4 | Developer Portal OpenAPI Sync | 2027-01-30 | In Progress",
            "T5 | Legacy Traffic Decommission | 2027-03-05 | Not Started",
            "",
            "Milestones:",
            "M1 | Core Gateway Staging | 2026-12-01 | Completed",
            "M2 | General Availability Cutover | 2027-03-15 | Pending",
        ],
    },
]


def ensure_sample_pdf_files() -> List[Path]:
    """Create all 10 sample project PDF files inside `data/raw/sample_pdfs/` if missing."""
    created: List[Path] = []
    SAMPLE_PDF_DIR.mkdir(parents=True, exist_ok=True)
    for spec in SAMPLE_SPECS:
        out_path = SAMPLE_PDF_DIR / str(spec["filename"])
        if not out_path.exists():
            c = canvas.Canvas(str(out_path), pagesize=letter)
            y = 750
            for line in spec["lines"]:
                c.drawString(50, y, str(line))
                y -= 18
                if y < 60:
                    c.showPage()
                    y = 750
            c.save()
        created.append(out_path)
    return created


def seed_projects_from_sample_pdfs(limit: int = 3) -> int:
    """Ingest sample project PDFs through the real PDF+NLP+ML+SQLite pipeline."""
    paths = ensure_sample_pdf_files()[:limit]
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
            extraction_confidence=doc_out.entities.overall_confidence,
        )
        if ok:
            count += 1
    return count


if __name__ == "__main__":
    generated = ensure_sample_pdf_files()
    print(f"Generated/verified {len(generated)} sample PDFs in {SAMPLE_PDF_DIR}")
    for p in generated:
        print(" -", p.name)
