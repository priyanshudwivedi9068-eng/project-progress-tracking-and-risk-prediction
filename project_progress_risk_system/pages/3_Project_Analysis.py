"""Page 3: Individual Project Progress & Schedule Analysis."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from database.db import list_projects
from reporting.pdf_report import generate_project_pdf_report
from services.historical_service import compute_historical_analytics
from services.prediction_service import run_and_persist_project_analysis
from services.project_service import get_project_full_detail
from utils.helpers import format_currency, safe_divide
from utils.ui_theme import apply_page_theme, render_kpi_card


st.set_page_config(page_title="Project Analysis", page_icon="📈", layout="wide")
apply_page_theme(
    "Project Progress Analysis",
    "Objective A deep dive: comparing deterministic task completion against ML-estimated progress, schedule deviation, and expected completion.",
)

projects = list_projects()
if not projects:
    st.info("No projects available yet. Upload a PDF document first.")
    st.stop()

project_map = {f"#{p['id']} — {p['name']}": p["id"] for p in projects}
selected_label = st.selectbox("Select Project", options=list(project_map.keys()))
selected_id = project_map[selected_label]

col_btn, col_dl, _ = st.columns([1.2, 1.4, 2.4])
with col_btn:
    if st.button("Refresh ML Progress Prediction", type="secondary"):
        run_and_persist_project_analysis(selected_id)
        st.success("Updated ML predictions from current SQLite project state.")
        st.rerun()

detail = get_project_full_detail(selected_id)
with col_dl:
    if detail and detail.get("prediction"):
        hist = compute_historical_analytics(selected_id)
        pdf_bytes = generate_project_pdf_report(detail, historical_analytics=hist)
        st.download_button(
            "Download Executive PDF Report",
            data=pdf_bytes,
            file_name=f"project_{selected_id}_executive_report.pdf",
            mime="application/pdf",
        )
if not detail:
    st.error("Project record could not be loaded.")
    st.stop()

proj = detail["project"]
pred = detail["prediction"]
live = detail["live_metrics"]
tasks = detail["tasks"]
milestones = detail["milestones"]

if pred is None:
    res = run_and_persist_project_analysis(selected_id)
    if res.get("success"):
        detail = get_project_full_detail(selected_id)
        pred = detail["prediction"]

# Top project card
st.markdown(
    f"""
    <div class="pm-card">
        <strong>{proj['name']}</strong> &nbsp;|&nbsp; Manager: {proj.get('project_manager') or 'Unassigned'}
        &nbsp;|&nbsp; Type: {proj.get('project_type')} &nbsp;|&nbsp; Complexity: {proj.get('project_complexity')}
        &nbsp;|&nbsp; Status: <b>{proj.get('status')}</b><br/>
        <span style="color:#4B5563;">{proj.get('description') or 'No description provided.'}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

if pred is None:
    st.warning("Insufficient task/budget/duration data to compute ML progress prediction. Edit project details in Project Management.")
    st.stop()

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card(
        "ML-Estimated Progress",
        f"{pred['estimated_progress']:.1f}%",
        f"Status: {pred['progress_status']}",
    )
with k2:
    render_kpi_card(
        "Actual Task Completion",
        f"{pred['actual_progress']:.1f}%",
        f"{live['completed_tasks']} / {live['total_tasks']} tasks done",
    )
with k3:
    render_kpi_card(
        "Expected Remaining Work",
        f"{pred['remaining_work_pct']:.1f}%",
        f"Schedule deviation: {pred['schedule_deviation_pct']:+.1f}%",
    )
with k4:
    render_kpi_card(
        "Expected Completion Date",
        pred.get("expected_completion_date") or "Insufficient Data",
        f"Planned deadline: {proj.get('deadline') or 'N/A'}",
    )

st.info(
    "**Why Actual Completion differs from ML-Estimated Progress:** Actual completion is simply "
    "`completed_tasks / total_tasks`, whereas the ML Regressor integrates milestone completion gates, overdue task drag, "
    "elapsed vs planned duration, budget utilization, and project complexity."
)

# Visual Comparison & Budget/Milestone Stats
c1, c2 = st.columns(2)
with c1:
    fig = go.Figure(
        data=[
            go.Bar(
                x=["Actual Task Completion", "ML-Estimated Progress", "Elapsed Time %"],
                y=[
                    pred["actual_progress"],
                    pred["estimated_progress"],
                    round(safe_divide(live["elapsed_duration"], live["planned_duration"], 0.0) * 100.0, 1),
                ],
                marker_color=["#64748B", "#2E5A88", "#D97706"],
                text=[
                    f"{pred['actual_progress']:.1f}%",
                    f"{pred['estimated_progress']:.1f}%",
                    f"{safe_divide(live['elapsed_duration'], live['planned_duration'], 0.0) * 100.0:.1f}%",
                ],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title="Progress vs Planned Time Pace",
        yaxis=dict(range=[0, 115], title="Percentage (%)"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.85)",
        height=340,
    )
    st.plotly_chart(fig, width="stretch")

with c2:
    budget = float(proj.get("budget") or 0.0)
    spent = float(proj.get("budget_spent") or 0.0)
    budget_pct = round(safe_divide(spent, budget, 0.0) * 100.0, 1)
    ms_pct = round(safe_divide(live["completed_milestones"], live["total_milestones"], 0.0) * 100.0, 1)

    b1, b2 = st.columns(2)
    with b1:
        render_kpi_card("Budget Utilization", f"{budget_pct:.1f}%", f"{format_currency(spent)} / {format_currency(budget)}")
    with b2:
        render_kpi_card(
            "Milestone Completion",
            f"{ms_pct:.1f}%",
            f"{live['completed_milestones']} / {live['total_milestones']} ({live['delayed_milestones']} delayed)",
        )

    st.markdown('<div class="pm-section-title">Task Breakdown</div>', unsafe_allow_html=True)
    t_df = pd.DataFrame(tasks)
    if not t_df.empty:
        status_counts = t_df["status"].value_counts().reset_index()
        status_counts.columns = ["Status", "Count"]
        st.dataframe(status_counts, width="stretch", hide_index=True)
    else:
        st.caption("No tasks recorded.")

t_col, m_col = st.columns(2)
with t_col:
    st.markdown('<div class="pm-section-title">Tasks</div>', unsafe_allow_html=True)
    if tasks:
        st.dataframe(pd.DataFrame(tasks)[["title", "deadline", "status"]], width="stretch", hide_index=True)
with m_col:
    st.markdown('<div class="pm-section-title">Milestones</div>', unsafe_allow_html=True)
    if milestones:
        st.dataframe(pd.DataFrame(milestones)[["title", "deadline", "status"]], width="stretch", hide_index=True)
