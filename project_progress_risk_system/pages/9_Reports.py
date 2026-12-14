"""Page 9: Automated Executive PDF Report Generation."""

from __future__ import annotations

import streamlit as st

from database.db import list_projects
from reporting.pdf_report import generate_project_pdf_report
from services.historical_service import compute_historical_analytics
from services.prediction_service import run_and_persist_project_analysis
from services.project_service import get_project_full_detail
from utils.ui_theme import apply_page_theme


st.set_page_config(page_title="Reports", page_icon="📑", layout="wide")
apply_page_theme(
    "Automated Executive Reports",
    "Generate professionally formatted downloadable PDF intelligence reports combining ML forecasts, 5D risk dimensions, SHAP explanations, historical trends, and recommendations.",
)

projects = list_projects()
if not projects:
    st.info("No projects available yet. Upload or create a project first.")
    st.stop()

pmap = {f"#{p['id']} — {p['name']}": p["id"] for p in projects}
sel_label = st.selectbox("Select Project for Report", options=list(pmap.keys()))
sel_id = pmap[sel_label]

detail = get_project_full_detail(sel_id)
if not detail:
    st.error("Project could not be loaded.")
    st.stop()

if not detail.get("prediction") or not detail.get("risk_analysis"):
    run_and_persist_project_analysis(sel_id)
    detail = get_project_full_detail(sel_id)

hist = compute_historical_analytics(sel_id)
pdf_bytes = generate_project_pdf_report(detail, historical_analytics=hist)

st.download_button(
    label="Download Executive PDF Report",
    data=pdf_bytes,
    file_name=f"project_{sel_id}_{detail['project']['name'].replace(' ', '_').lower()}_report.pdf",
    mime="application/pdf",
    type="primary",
)

pred = detail.get("prediction") or {}
risk = detail.get("risk_analysis") or {}

st.markdown("### Report Preview Summary")
c1, c2 = st.columns(2)
with c1:
    st.write("**Project:**", detail["project"]["name"])
    st.write("**Manager:**", detail["project"].get("project_manager") or "Unassigned")
    st.write("**Actual Progress:**", f"{pred.get('actual_progress', 0.0):.1f}%")
    st.write("**ML-Estimated Progress:**", f"{pred.get('estimated_progress', 0.0):.1f}%")
with c2:
    st.write("**Delay Probability:**", f"{float(risk.get('delay_probability', 0.0)) * 100:.1f}%")
    st.write("**Risk Category:**", risk.get("risk_category", "N/A"))
    st.write("**Historical Snapshots Included:**", hist.get("snapshot_count", 0))
    st.write("**Recommendations Included:**", len(risk.get("recommendations", [])))
