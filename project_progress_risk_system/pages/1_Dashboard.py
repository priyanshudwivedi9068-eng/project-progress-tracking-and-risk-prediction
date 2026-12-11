"""Page 1: Executive Overview Dashboard backed strictly by live SQLite data."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from services.project_service import get_portfolio_dashboard_summary
from utils.charts import (
    chart_progress_comparison,
    chart_project_status_counts,
    chart_risk_distribution,
)
from utils.helpers import format_currency
from utils.sample_data import seed_projects_from_sample_pdfs
from utils.ui_theme import apply_page_theme, render_kpi_card


st.set_page_config(page_title="Overview Dashboard", page_icon="📊", layout="wide")
apply_page_theme(
    "Overview Dashboard",
    "Real-time portfolio health, ML progress estimates, risk exposure, and recent project activity.",
)

summary = get_portfolio_dashboard_summary()

if summary["total_projects"] == 0:
    st.warning("No projects found in the SQLite database yet.")
    st.write("Upload a PDF on **Upload Document** or ingest sample PDF reports below to populate the dashboard.")
    if st.button("Process Sample Project PDFs", type="primary"):
        count = seed_projects_from_sample_pdfs()
        st.success(f"Ingested {count} sample projects.")
        st.rerun()
    st.stop()

# KPI Row
k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    render_kpi_card("Total Projects", str(summary["total_projects"]), "Active database records")
with k2:
    render_kpi_card("Avg ML Progress", f"{summary['avg_progress']:.1f}%", f"Task avg: {summary['task_completion_pct']:.1f}%")
with k3:
    render_kpi_card("Projects At Risk", str(summary["at_risk_projects"]), "Medium or High risk")
with k4:
    render_kpi_card("Delayed Projects", str(summary["delayed_projects"]), "Flagged by delay model")
with k5:
    render_kpi_card(
        "Budget Utilization",
        f"{summary['overall_budget_utilization']:.1f}%",
        f"{format_currency(summary['total_spent'])} / {format_currency(summary['total_budget'])}",
    )

projects_df = pd.DataFrame(summary["projects"])

# Charts Row
c1, c2 = st.columns([1.45, 1.0])
with c1:
    st.plotly_chart(chart_progress_comparison(projects_df), width="stretch")
with c2:
    st.plotly_chart(chart_risk_distribution(projects_df), width="stretch")

c3, c4 = st.columns([1.0, 1.45])
with c3:
    st.plotly_chart(chart_project_status_counts(projects_df), width="stretch")
with c4:
    st.markdown('<div class="pm-section-title">Project Completion & Activity Summary</div>', unsafe_allow_html=True)
    display_cols = [
        "name",
        "project_manager",
        "status",
        "actual_progress",
        "estimated_progress",
        "risk_category",
        "delay_probability",
        "budget_utilization_pct",
        "deadline",
    ]
    pretty_df = projects_df[display_cols].rename(
        columns={
            "name": "Project",
            "project_manager": "Manager",
            "status": "Status",
            "actual_progress": "Actual %",
            "estimated_progress": "ML Est. %",
            "risk_category": "Risk",
            "delay_probability": "Delay Prob %",
            "budget_utilization_pct": "Budget Used %",
            "deadline": "Deadline",
        }
    )
    st.dataframe(pretty_df, width="stretch", hide_index=True)

st.caption(
    f"Portfolio Task Totals: {summary['completed_tasks']} of {summary['total_tasks']} tasks completed "
    f"({summary['task_completion_pct']:.1f}%)."
)
