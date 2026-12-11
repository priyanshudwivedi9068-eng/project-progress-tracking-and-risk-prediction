"""Main Streamlit entry point for the AI-Powered Project Progress & Risk Analysis System."""

from __future__ import annotations

import streamlit as st

from database.db import init_db
from services.project_service import get_portfolio_dashboard_summary
from utils.sample_data import seed_projects_from_sample_pdfs
from utils.ui_theme import apply_page_theme, render_kpi_card


st.set_page_config(
    page_title="AI Project Progress & Risk System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_db()
apply_page_theme(
    "AI-Powered Project Progress & Risk Analysis System",
    "Document intelligence, dual-objective ML forecasting, and explainable project risk management.",
)

summary = get_portfolio_dashboard_summary()

col1, col2, col3, col4 = st.columns(4)
with col1:
    render_kpi_card("Tracked Projects", str(summary["total_projects"]), "Stored in SQLite database")
with col2:
    render_kpi_card("Avg ML Progress", f"{summary['avg_progress']:.1f}%", "Estimated completion")
with col3:
    render_kpi_card("Projects At Risk", str(summary["at_risk_projects"]), "Medium / High risk exposure")
with col4:
    render_kpi_card("Budget Utilization", f"{summary['overall_budget_utilization']:.1f}%", "Across active portfolio")

st.markdown('<div class="pm-section-title">System Architecture & Workflow</div>', unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown(
        """
        <div class="pm-card">
            <strong>1. Document Intelligence</strong><br/>
            Upload PDF project proposals, schedules, or status reports. PyMuPDF + NLP extracts metadata,
            tasks, milestones, dates, and budgets for your review before saving.
        </div>
        """,
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        """
        <div class="pm-card">
            <strong>2. Dual ML Prediction Objectives</strong><br/>
            <b>Objective A:</b> Estimates true project progress using Random Forest / XGBoost.<br/>
            <b>Objective B:</b> Predicts delay probability & Low/Medium/High risk.
        </div>
        """,
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        """
        <div class="pm-card">
            <strong>3. Explainable Risk Engine</strong><br/>
            Breaks down Schedule, Budget, Task, Milestone, and Performance risks with SHAP feature
            attributions and targeted corrective recommendations.
        </div>
        """,
        unsafe_allow_html=True,
    )

if summary["total_projects"] == 0:
    st.info(
        "Your SQLite project database is currently empty. Use **Upload Document** in the sidebar to ingest a project PDF, "
        "or generate and process 3 sample project PDFs through the full NLP + ML pipeline below."
    )
    if st.button("Ingest 3 Sample Project PDFs into Database", type="primary"):
        added = seed_projects_from_sample_pdfs()
        st.success(f"Processed and saved {added} sample projects via PDF extraction and ML inference.")
        st.rerun()
else:
    st.success(
        f"Database ready with {summary['total_projects']} tracked project(s). "
        "Navigate using the sidebar pages to inspect dashboards, analyze risks, or manage tasks."
    )
