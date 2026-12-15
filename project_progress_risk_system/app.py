"""Main Streamlit entry point for the AI-Powered Project Progress & Risk Analysis System."""

from __future__ import annotations

from datetime import date, timedelta
import pandas as pd
import streamlit as st

from config import COMPLEXITY_LEVELS, PROJECT_TYPES, TASK_STATUSES
from database.db import init_db
from services.project_service import (
    get_portfolio_dashboard_summary,
    get_project_full_detail,
    save_new_project_with_items,
    update_project_and_reanalyze,
)
from utils.sample_data import seed_projects_from_sample_pdfs
from utils.ui_theme import apply_page_theme, render_kpi_card, risk_badge_html


st.set_page_config(
    page_title="AI Project Progress & Risk System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_db()
apply_page_theme(
    "AI-Powered Project Progress & Risk Analysis System",
    "Upload project PDFs, run dual ML forecasting, inspect SHAP risk drivers, and manage tasks in one place.",
)

summary = get_portfolio_dashboard_summary()

# Portfolio KPIs
col1, col2, col3, col4 = st.columns(4)
with col1:
    render_kpi_card("Tracked Projects", str(summary["total_projects"]), "Stored in SQLite database", accent="navy")
with col2:
    render_kpi_card("Avg ML Progress", f"{summary['avg_progress']:.1f}%", "Estimated completion", accent="teal")
with col3:
    render_kpi_card("Projects At Risk", str(summary["at_risk_projects"]), "Medium / High risk exposure", accent="coral")
with col4:
    render_kpi_card("Budget Utilization", f"{summary['overall_budget_utilization']:.1f}%", "Across active portfolio", accent="amber")

# Primary Navigation & Action Cards
st.markdown('<div class="pm-section-title">Choose a Task or Open a Workspace</div>', unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown(
        """
        <div class="pm-card" style="border-left: 4px solid #2E5A88; background: linear-gradient(135deg, #F6F9FD 0%, #FFFFFF 100%);">
            <strong style="color:#1E3A5F;">1. Document Intelligence</strong><br/>
            Upload a project PDF (proposal, schedule, budget, or status report). PyMuPDF + NLP extracts
            tasks, milestones, dates, and budgets for your review.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/2_Upload_Document.py", label="Upload Project PDF", icon="📄", width="stretch")
    st.page_link("pages/1_Dashboard.py", label="Open Overview Dashboard", icon="📊", width="stretch")

with c2:
    st.markdown(
        """
        <div class="pm-card" style="border-left: 4px solid #0F766E; background: linear-gradient(135deg, #F2FAF8 0%, #FFFFFF 100%);">
            <strong style="color:#0F766E;">2. Dual ML Progress &amp; Forecasting</strong><br/>
            Compare deterministic task completion against ML-estimated progress, expected remaining work,
            and projected completion dates.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/3_Project_Analysis.py", label="Analyze Project Progress", icon="📈", width="stretch")
    st.page_link("pages/5_Model_Performance.py", label="Inspect ML & Kaggle Metrics", icon="🧪", width="stretch")

with c3:
    st.markdown(
        """
        <div class="pm-card" style="border-left: 4px solid #D97706; background: linear-gradient(135deg, #FFFBF2 0%, #FFFFFF 100%);">
            <strong style="color:#92400E;">3. Risk Engine &amp; Task Management</strong><br/>
            Inspect delay probability, SHAP contributing factors, corrective actions, or update project
            tasks and milestones.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("pages/4_Risk_Prediction.py", label="Run Risk & SHAP Analysis", icon="🛡️", width="stretch")
    st.page_link("pages/6_Project_Management.py", label="Manage Projects & Tasks", icon="🗂️", width="stretch")

q_nav1, q_nav2, q_nav3, q_nav4 = st.columns(4)
with q_nav1:
    st.page_link("pages/7_Historical_Trends.py", label="Historical Trends", icon="📉", width="stretch")
with q_nav2:
    st.page_link("pages/8_What_If_Simulation.py", label="What-If Simulator", icon="🎛️", width="stretch")
with q_nav3:
    st.page_link("pages/9_Reports.py", label="Executive PDF Reports", icon="📑", width="stretch")
with q_nav4:
    st.page_link("pages/10_Settings_and_Users.py", label="Users, RBAC & Audit", icon="⚙️", width="stretch")

st.divider()

if summary["total_projects"] == 0:
    st.info(
        "Your SQLite project database is currently empty. Upload a PDF above, create a project below, "
        "or ingest 3 sample project PDFs through the full NLP + ML pipeline."
    )
    if st.button("Ingest 3 Sample Project PDFs into Database", type="primary"):
        added = seed_projects_from_sample_pdfs()
        st.success(f"Processed and saved {added} sample projects via PDF extraction and ML inference.")
        st.rerun()
else:
    st.markdown('<div class="pm-section-title">Quick Interactive Task & Risk Workspace</div>', unsafe_allow_html=True)
    projects_df = pd.DataFrame(summary["projects"])
    proj_map = {f"#{row['id']} — {row['name']} ({row['status']})": int(row["id"]) for _, row in projects_df.iterrows()}
    selected_label = st.selectbox("Select an Active Project to Inspect or Update Tasks", options=list(proj_map.keys()))
    selected_id = proj_map[selected_label]
    detail = get_project_full_detail(selected_id)

    if detail:
        proj = detail["project"]
        pred = detail["prediction"]
        risk = detail["risk_analysis"]

        m1, m2, m3 = st.columns(3)
        with m1:
            est_val = f"{pred['estimated_progress']:.1f}%" if pred else "N/A"
            act_val = f"Actual tasks: {pred['actual_progress']:.1f}%" if pred else ""
            render_kpi_card("ML Estimated Progress", est_val, act_val)
        with m2:
            prob_val = f"{risk['delay_probability'] * 100:.1f}%" if risk else "N/A"
            score_val = f"Risk score: {risk['overall_risk_score']:.1f}/100" if risk else ""
            render_kpi_card("Delay Probability", prob_val, score_val)
        with m3:
            badge = risk_badge_html(risk["risk_category"]) if risk else ""
            st.markdown(
                f"""
                <div class="pm-card">
                    <div class="pm-kpi-label">Current Risk Verdict</div>
                    <div style="margin-top:0.45rem;">{badge}</div>
                    <div class="pm-kpi-sub" style="margin-top:0.55rem;">Deadline: {proj.get('deadline') or 'N/A'}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.form(f"home_quick_tasks_{selected_id}"):
            st.markdown("**Update Task Statuses Directly (auto-recalculates ML Progress & Risk)**")
            tasks = detail["tasks"]
            t_df = (
                pd.DataFrame(tasks)[["title", "description", "deadline", "status"]]
                if tasks
                else pd.DataFrame([{"title": "", "description": "", "deadline": "", "status": "Not Started"}])
            )
            edited_tasks = st.data_editor(
                t_df,
                num_rows="dynamic",
                width="stretch",
                column_config={
                    "title": st.column_config.TextColumn("Task Title", required=True),
                    "description": st.column_config.TextColumn("Description"),
                    "deadline": st.column_config.TextColumn("Deadline (YYYY-MM-DD)"),
                    "status": st.column_config.SelectboxColumn("Status", options=TASK_STATUSES, default="Not Started"),
                },
                key=f"home_tasks_editor_{selected_id}",
            )
            if st.form_submit_button("Save Tasks & Recalculate ML Predictions", type="primary"):
                clean_tasks = [
                    r for r in edited_tasks.fillna("").to_dict(orient="records") if str(r.get("title", "")).strip()
                ]
                if not clean_tasks:
                    st.error("Keep at least 1 task for ML prediction.")
                else:
                    ok, res = update_project_and_reanalyze(selected_id, tasks=clean_tasks)
                    if ok:
                        st.success("Tasks saved and ML predictions updated!")
                        st.rerun()
                    else:
                        for err in res.get("errors", []):
                            st.error(err)

with st.expander("Quick Create a New Project Manually (without PDF upload)"):
    with st.form("home_create_project_form"):
        qc1, qc2 = st.columns(2)
        with qc1:
            q_name = st.text_input("Project Name *")
            q_manager = st.text_input("Project Manager")
            q_type = st.selectbox("Project Type", options=PROJECT_TYPES)
            q_comp = st.selectbox("Complexity", options=COMPLEXITY_LEVELS, index=1)
        with qc2:
            q_start = st.date_input("Start Date", value=date.today() - timedelta(days=30))
            q_deadline = st.date_input("Deadline", value=date.today() + timedelta(days=90))
            q_budget = st.number_input("Total Budget ($)", min_value=1000.0, value=150000.0, step=5000.0)
            q_spent = st.number_input("Budget Spent ($)", min_value=0.0, value=45000.0, step=5000.0)
        q_desc = st.text_area("Description", height=70)
        q_tasks_df = st.data_editor(
            pd.DataFrame(
                [
                    {"title": "Requirements & Planning", "description": "Initial scope", "deadline": (date.today() - timedelta(days=10)).isoformat(), "status": "Completed"},
                    {"title": "Core Implementation", "description": "Primary build", "deadline": (date.today() + timedelta(days=30)).isoformat(), "status": "In Progress"},
                ]
            ),
            num_rows="dynamic",
            width="stretch",
            column_config={
                "title": st.column_config.TextColumn("Task Title", required=True),
                "description": st.column_config.TextColumn("Description"),
                "deadline": st.column_config.TextColumn("Deadline (YYYY-MM-DD)"),
                "status": st.column_config.SelectboxColumn("Status", options=TASK_STATUSES, default="Not Started"),
            },
            key="home_new_project_tasks",
        )
        if st.form_submit_button("Create Project & Run ML Analysis", type="primary"):
            clean_q_tasks = [
                r for r in q_tasks_df.fillna("").to_dict(orient="records") if str(r.get("title", "")).strip()
            ]
            elapsed = max(1, (date.today() - q_start).days) if date.today() >= q_start else 0
            ok, res = save_new_project_with_items(
                project_data={
                    "name": q_name.strip(),
                    "description": q_desc.strip(),
                    "project_manager": q_manager.strip(),
                    "project_type": q_type,
                    "project_complexity": q_comp,
                    "start_date": q_start.isoformat(),
                    "deadline": q_deadline.isoformat(),
                    "elapsed_duration": elapsed,
                    "budget": q_budget,
                    "budget_spent": q_spent,
                    "resource_utilization": 0.78,
                },
                tasks=clean_q_tasks,
                milestones=[],
            )
            if ok:
                st.success(f"Created project #{res['project_id']} and ran ML forecasts!")
                st.rerun()
            else:
                for err in res.get("errors", []):
                    st.error(err)
