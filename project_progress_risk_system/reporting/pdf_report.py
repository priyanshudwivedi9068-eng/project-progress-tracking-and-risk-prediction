"""Downloadable professional PDF report generator using ReportLab."""

from __future__ import annotations

from datetime import datetime, timezone
import io
from typing import Any, Dict, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from utils.helpers import format_currency


def generate_project_pdf_report(
    detail: Dict[str, Any],
    historical_analytics: Optional[Dict[str, Any]] = None,
) -> bytes:
    """Render an executive multi-section PDF report for a project and return raw PDF bytes."""
    proj = detail["project"]
    pred = detail.get("prediction") or {}
    risk = detail.get("risk_analysis") or {}
    live = detail.get("live_metrics") or {}

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle", parent=styles["Heading1"], fontSize=18, textColor=colors.HexColor("#1E3A5F"), spaceAfter=6
    )
    h2_style = ParagraphStyle(
        "SectionH2", parent=styles["Heading2"], fontSize=13, textColor=colors.HexColor("#2E5A88"), spaceBefore=12, spaceAfter=6
    )
    body_style = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=9.5, leading=13)

    story = []
    story.append(Paragraph(f"Executive Project Intelligence Report: {proj['name']}", title_style))
    gen_time = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    story.append(
        Paragraph(
            f"Generated: {gen_time} | Manager: {proj.get('project_manager') or 'Unassigned'} | "
            f"Type: {proj.get('project_type')} | Complexity: {proj.get('project_complexity')} | "
            f"Model Version: {pred.get('model_version', '2.0.0')}",
            body_style,
        )
    )
    story.append(Spacer(1, 10))

    if proj.get("description"):
        story.append(Paragraph(f"<b>Scope Overview:</b> {proj['description']}", body_style))
        story.append(Spacer(1, 8))

    # 1. KPI Summary Table
    story.append(Paragraph("1. Progress & Delay Forecast Summary", h2_style))
    budget = float(proj.get("budget") or 0.0)
    spent = float(proj.get("budget_spent") or 0.0)
    kpi_data = [
        ["Metric", "Observed / Predicted Value", "Metric", "Observed / Predicted Value"],
        [
            "Actual Task Completion",
            f"{pred.get('actual_progress', 0.0):.1f}% ({live.get('completed_tasks', 0)}/{live.get('total_tasks', 0)})",
            "ML-Estimated Progress",
            f"{pred.get('estimated_progress', 0.0):.1f}% ({pred.get('progress_status', 'N/A')})",
        ],
        [
            "Delay Probability",
            f"{float(risk.get('delay_probability', pred.get('delay_probability', 0.0))) * 100:.1f}%",
            "Risk Category / Score",
            f"{risk.get('risk_category', 'N/A')} ({risk.get('overall_risk_score', 0.0):.1f}/100)",
        ],
        [
            "Planned Deadline",
            str(proj.get("deadline") or "N/A"),
            "Expected Completion",
            str(pred.get("expected_completion_date") or "Insufficient Data"),
        ],
        [
            "Budget Utilization",
            f"{format_currency(spent)} / {format_currency(budget)}",
            "Prediction Date",
            str(pred.get("predicted_at", gen_time))[:16],
        ],
    ]
    kpi_table = Table(kpi_data, colWidths=[1.55 * inch, 1.95 * inch, 1.55 * inch, 1.95 * inch])
    kpi_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2E5A88")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D1D5DB")),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F9FAFB")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(kpi_table)

    # 2. Risk Dimensions
    indicators = risk.get("risk_indicators") or {}
    if indicators:
        story.append(Paragraph("2. Five-Dimensional Risk Assessment", h2_style))
        dim_rows = [["Risk Dimension", "Score (/100)", "Severity", "Assessment Basis"]]
        for name, info in indicators.items():
            dim_rows.append([name, f"{info.get('score', 0.0):.1f}", info.get("severity", "N/A"), info.get("source", "Rule-based")])
        dim_table = Table(dim_rows, colWidths=[2.0 * inch, 1.1 * inch, 1.1 * inch, 2.8 * inch])
        dim_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#374151")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D1D5DB")),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(dim_table)

    # 3. SHAP Explanations
    factors = risk.get("contributing_factors") or []
    if factors:
        story.append(Paragraph("3. Model Explainability (SHAP Drivers)", h2_style))
        if risk.get("explanation"):
            story.append(Paragraph(risk["explanation"], body_style))
            story.append(Spacer(1, 6))
        shap_rows = [["Feature", "Observed Value", "SHAP Impact", "Effect"]]
        for f in factors[:6]:
            shap_rows.append([f["label"], str(f.get("value", "N/A")), f"{f['impact']:+.4f}", f["direction"]])
        shap_table = Table(shap_rows, colWidths=[2.4 * inch, 1.3 * inch, 1.2 * inch, 2.1 * inch])
        shap_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F766E")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D1D5DB")),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(shap_table)

    # 4. Historical Trends
    if historical_analytics and historical_analytics.get("has_history"):
        story.append(Paragraph("4. Historical Progress Velocity & Trend Summary", h2_style))
        story.append(
            Paragraph(
                f"Tracked Snapshots: {historical_analytics['snapshot_count']} | "
                f"Avg Velocity: {historical_analytics['average_velocity_pct']:+.2f}%/snapshot | "
                f"Latest Velocity: {historical_analytics['latest_velocity_pct']:+.2f}% | "
                f"Overdue Task Growth: {historical_analytics['overdue_growth']:+d}<br/>"
                f"<b>Trend Verdict:</b> {historical_analytics['slowdown_reason']}",
                body_style,
            )
        )

    # 5. Recommendations
    recs = risk.get("recommendations") or []
    if recs:
        story.append(Paragraph("5. Recommended Corrective Actions", h2_style))
        rec_rows = [["Priority", "Risk Area", "Detected Trigger & Recommended Action"]]
        for r in recs:
            rec_rows.append(
                [
                    r["priority"],
                    r["risk_area"],
                    Paragraph(f"<b>Trigger:</b> {r['trigger']}<br/><b>Action:</b> {r['action']}", body_style),
                ]
            )
        rec_table = Table(rec_rows, colWidths=[0.85 * inch, 1.45 * inch, 4.7 * inch])
        rec_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#92400E")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D1D5DB")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(rec_table)

    doc.build(story)
    return buf.getvalue()
