"""Page 6: Project Management — Search, Filter, Edit Metadata, Update Tasks/Milestones, and Delete."""

from __future__ import annotations

from datetime import date
import pandas as pd
import streamlit as st

from config import COMPLEXITY_LEVELS, MILESTONE_STATUSES, PROJECT_STATUSES, PROJECT_TYPES, TASK_STATUSES
from database.db import delete_project, list_projects
from services.project_service import get_project_full_detail, update_project_and_reanalyze
from utils.helpers import parse_date_safe
from utils.ui_theme import apply_page_theme


st.set_page_config(page_title="Project Management", page_icon="🗂️", layout="wide")
apply_page_theme(
    "Project Management",
    "Search, filter, update tasks and milestones, recalculate ML forecasts, or remove archived projects.",
)

# Search & filter bar
f1, f2 = st.columns([2.2, 1])
with f1:
    search_query = st.text_input("Search by project name, manager, or type", placeholder="e.g. Cloud ERP, Elena...")
with f2:
    status_filter = st.selectbox("Filter by Status", options=["All", *PROJECT_STATUSES])

projects = list_projects(search=search_query, status=status_filter)

if not projects:
    st.info("No matching projects found.")
    st.stop()

overview_df = pd.DataFrame(projects)[
    ["id", "name", "project_manager", "project_type", "project_complexity", "status", "deadline", "budget", "budget_spent"]
]
st.dataframe(overview_df, width="stretch", hide_index=True)

st.divider()
proj_choices = {f"#{p['id']} — {p['name']}": p["id"] for p in projects}
selected_label = st.selectbox("Select Project to Edit or Delete", options=list(proj_choices.keys()))
selected_id = proj_choices[selected_label]

detail = get_project_full_detail(selected_id)
if not detail:
    st.error("Selected project not found.")
    st.stop()

proj = detail["project"]
tasks = detail["tasks"]
milestones = detail["milestones"]

with st.form(f"edit_project_form_{selected_id}"):
    st.markdown('<div class="pm-section-title">Edit Project Metadata</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        name = st.text_input("Project Name *", value=proj["name"])
        manager = st.text_input("Project Manager", value=proj.get("project_manager") or "")
        ptype_idx = PROJECT_TYPES.index(proj["project_type"]) if proj.get("project_type") in PROJECT_TYPES else 0
        project_type = st.selectbox("Project Type", options=PROJECT_TYPES, index=ptype_idx)
        comp_idx = COMPLEXITY_LEVELS.index(proj["project_complexity"]) if proj.get("project_complexity") in COMPLEXITY_LEVELS else 1
        project_complexity = st.selectbox("Project Complexity", options=COMPLEXITY_LEVELS, index=comp_idx)

    with c2:
        start_val = st.date_input("Start Date", value=parse_date_safe(proj.get("start_date")) or date.today())
        deadline_val = st.date_input("Deadline", value=parse_date_safe(proj.get("deadline")) or date.today())
        budget_val = st.number_input("Total Budget ($)", min_value=0.0, value=float(proj.get("budget") or 0.0), step=1000.0)
        spent_val = st.number_input("Budget Spent ($)", min_value=0.0, value=float(proj.get("budget_spent") or 0.0), step=1000.0)

    description = st.text_area("Description", value=proj.get("description") or "", height=80)
    res_pct = st.slider(
        "Resource Utilization (%)",
        min_value=20,
        max_value=130,
        value=int(round(float(proj.get("resource_utilization") or 0.78) * 100)),
    )

    st.markdown("**Update Tasks**")
    tasks_df = pd.DataFrame(tasks)[["title", "description", "deadline", "status"]] if tasks else pd.DataFrame(
        [{"title": "", "description": "", "deadline": "", "status": "Not Started"}]
    )
    edited_tasks = st.data_editor(
        tasks_df,
        num_rows="dynamic",
        width="stretch",
        column_config={
            "title": st.column_config.TextColumn("Task Title", required=True),
            "description": st.column_config.TextColumn("Description"),
            "deadline": st.column_config.TextColumn("Deadline (YYYY-MM-DD)"),
            "status": st.column_config.SelectboxColumn("Status", options=TASK_STATUSES, default="Not Started"),
        },
        key=f"edit_tasks_{selected_id}",
    )

    st.markdown("**Update Milestones**")
    ms_df = pd.DataFrame(milestones)[["title", "description", "deadline", "status"]] if milestones else pd.DataFrame(
        [{"title": "", "description": "", "deadline": "", "status": "Pending"}]
    )
    edited_ms = st.data_editor(
        ms_df,
        num_rows="dynamic",
        width="stretch",
        column_config={
            "title": st.column_config.TextColumn("Milestone Title", required=True),
            "description": st.column_config.TextColumn("Description"),
            "deadline": st.column_config.TextColumn("Deadline (YYYY-MM-DD)"),
            "status": st.column_config.SelectboxColumn("Status", options=MILESTONE_STATUSES, default="Pending"),
        },
        key=f"edit_ms_{selected_id}",
    )

    save_clicked = st.form_submit_button("Save Changes & Re-Run ML Predictions", type="primary")

if save_clicked:
    clean_tasks = [r for r in edited_tasks.fillna("").to_dict(orient="records") if str(r.get("title", "")).strip()]
    clean_ms = [r for r in edited_ms.fillna("").to_dict(orient="records") if str(r.get("title", "")).strip()]
    elapsed_days = max(1, (date.today() - start_val).days) if date.today() >= start_val else 0

    updates = {
        "name": name.strip(),
        "description": description.strip(),
        "project_manager": manager.strip(),
        "project_type": project_type,
        "project_complexity": project_complexity,
        "start_date": start_val.isoformat(),
        "deadline": deadline_val.isoformat(),
        "elapsed_duration": elapsed_days,
        "budget": budget_val,
        "budget_spent": spent_val,
        "resource_utilization": round(res_pct / 100.0, 3),
    }

    ok, res = update_project_and_reanalyze(
        selected_id,
        project_updates=updates,
        tasks=clean_tasks,
        milestones=clean_ms,
    )
    if not ok:
        for err in res.get("errors", []):
            st.error(err)
    else:
        st.success("Project updated and ML predictions recalculated!")
        st.rerun()

# Delete project with confirmation
with st.expander("Danger Zone — Delete Project"):
    st.warning(f"Deleting **{proj['name']}** permanently removes the project, tasks, milestones, document metadata, and predictions.")
    confirm_del = st.checkbox(f"I confirm I want to delete project #{selected_id} ({proj['name']})", key=f"confirm_del_{selected_id}")
    if st.button("Delete Project Permanently", disabled=not confirm_del, type="secondary"):
        if delete_project(selected_id):
            st.success(f"Deleted project #{selected_id}.")
            st.rerun()
        else:
            st.error("Failed to delete project.")
