"""Page 7: Historical Progress Tracking, Velocity Analytics, and Real-World Jira Flow Curves."""

from __future__ import annotations

from datetime import date
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from database.db import list_projects
from services.historical_service import (
    compute_historical_analytics,
    load_real_jira_flow_projects,
    record_snapshot_from_current_state,
)
from services.prediction_service import run_and_persist_project_analysis
from utils.charts import chart_historical_progress
from utils.ui_theme import apply_page_theme, render_kpi_card


st.set_page_config(page_title="Historical Trends", page_icon="📉", layout="wide")
apply_page_theme(
    "Historical Progress Tracking & Velocity Trends",
    "Track periodic project snapshots, completion velocity, slowdown alerts, and real-world Jira weekly flow trajectories.",
)

tab_proj, tab_jira = st.tabs(["Tracked Project Snapshots", "Real-World Jira Weekly Flow (590 Projects)"])

with tab_proj:
    projects = list_projects()
    if not projects:
        st.info("No projects in database yet. Upload or create a project first.")
    else:
        pmap = {f"#{p['id']} — {p['name']}": p["id"] for p in projects}
        sel_label = st.selectbox("Select Project", options=list(pmap.keys()))
        sel_id = pmap[sel_label]

        with st.expander("Record New Periodic Snapshot (e.g., Week 2, Week 3...)"):
            with st.form(f"record_snap_{sel_id}"):
                c1, c2 = st.columns(2)
                with c1:
                    s_date = st.date_input("Snapshot Date", value=date.today())
                with c2:
                    w_label = st.text_input("Period / Week Label", placeholder="e.g. Week 2")
                notes = st.text_input("Status Notes", placeholder="Summary of progress or blockers...")
                if st.form_submit_button("Capture Snapshot from Current State", type="primary"):
                    run_and_persist_project_analysis(sel_id)
                    record_snapshot_from_current_state(
                        sel_id, snapshot_date=s_date.isoformat(), week_label=w_label.strip(), notes=notes.strip()
                    )
                    st.success("Snapshot captured and trend metrics updated.")
                    st.rerun()

        hist = compute_historical_analytics(sel_id)
        if not hist["has_history"]:
            st.info("No snapshots recorded for this project yet. Capture an initial snapshot above.")
        else:
            k1, k2, k3, k4 = st.columns(4)
            with k1:
                render_kpi_card("Tracked Snapshots", str(hist["snapshot_count"]), "Chronological checkpoints")
            with k2:
                render_kpi_card("Avg Velocity", f"{hist['average_velocity_pct']:+.1f}%", "Per snapshot period")
            with k3:
                render_kpi_card("Latest Velocity", f"{hist['latest_velocity_pct']:+.1f}%", f"Delta: {hist['velocity_change_pct']:+.1f}%")
            with k4:
                render_kpi_card("Overdue Task Growth", f"{hist['overdue_growth']:+d}", f"Burn growth: ${hist['budget_burn_growth']:+,.0f}")

            if hist["is_slowing_down"]:
                st.warning(f"**Slowdown Detected:** {hist['slowdown_reason']}")
            else:
                st.success(f"**Trajectory Status:** {hist['slowdown_reason']}")

            snap_df = pd.DataFrame(hist["snapshots"])
            st.plotly_chart(chart_historical_progress(snap_df), width="stretch")

            cols_show = [
                "week_label",
                "snapshot_date",
                "actual_progress",
                "estimated_progress",
                "velocity_delta_pct",
                "overdue_tasks",
                "budget_utilization_pct",
                "milestone_completion_pct",
                "notes",
            ]
            st.dataframe(snap_df[cols_show], width="stretch", hide_index=True)

with tab_jira:
    st.markdown("### Real-World Open-Source Project Flow (`ma-pmo/jira-project-flow`, CC-BY-4.0)")
    flow_list = load_real_jira_flow_projects(limit=30)
    if not flow_list:
        st.info("Real-world Jira flow dataset not found. Run `python -m ml.real_datasets`.")
    else:
        fmap = {f"{item['id']} ({item['collection']})": item for item in flow_list}
        chosen = st.selectbox("Select Real Jira Project", options=list(fmap.keys()))
        item = fmap[chosen]

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=item["timestamps"], y=item["created"], mode="lines+markers", name="Weekly Created Issues"))
        fig.add_trace(go.Scatter(x=item["timestamps"], y=item["resolved"], mode="lines+markers", name="Weekly Resolved Issues"))
        fig.add_trace(go.Scatter(x=item["timestamps"], y=item["open"], mode="lines", name="Open Backlog", line=dict(dash="dot")))
        fig.update_layout(
            title=f"{item['id']} — Recent 26-Week Real Flow Trajectory",
            xaxis_title="Week",
            yaxis_title="Issue Count",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(255,255,255,0.85)",
            height=380,
        )
        st.plotly_chart(fig, width="stretch")
