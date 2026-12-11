"""Page 4: Delay Risk Prediction, SHAP Explainability, and Corrective Recommendations."""

from __future__ import annotations

import streamlit as st

from database.db import list_projects
from services.prediction_service import run_and_persist_project_analysis
from services.project_service import get_project_full_detail
from utils.charts import chart_delay_gauge, chart_risk_dimensions, chart_shap_factors
from utils.ui_theme import apply_page_theme, render_kpi_card, risk_badge_html


st.set_page_config(page_title="Risk Prediction", page_icon="🛡️", layout="wide")
apply_page_theme(
    "Delay & Risk Prediction",
    "Objective B ML classification, 5-dimensional risk breakdown, SHAP explainability, and targeted mitigation actions.",
)

projects = list_projects()
if not projects:
    st.info("No projects in database yet. Upload a project PDF first.")
    st.stop()

project_map = {f"#{p['id']} — {p['name']}": p["id"] for p in projects}
selected_label = st.selectbox("Select Project to Assess", options=list(project_map.keys()))
selected_id = project_map[selected_label]

if st.button("Re-Run ML Risk Assessment", type="secondary"):
    run_and_persist_project_analysis(selected_id)
    st.success("Risk analysis refreshed.")
    st.rerun()

detail = get_project_full_detail(selected_id)
if not detail:
    st.error("Project could not be loaded.")
    st.stop()

risk = detail["risk_analysis"]
if risk is None:
    res = run_and_persist_project_analysis(selected_id)
    if res.get("success"):
        detail = get_project_full_detail(selected_id)
        risk = detail["risk_analysis"]

if risk is None:
    st.warning("Insufficient project metrics to compute risk prediction.")
    st.stop()

# Top KPI summary + Gauge
g_col, k_col = st.columns([1.05, 1.5])
with g_col:
    st.plotly_chart(chart_delay_gauge(float(risk["delay_probability"])), width="stretch")

with k_col:
    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card(
            "Delay Probability",
            f"{float(risk['delay_probability']) * 100:.1f}%",
            "Predicted by trained classifier",
        )
    with c2:
        render_kpi_card(
            "Performance Risk Score",
            f"{float(risk['overall_risk_score']):.1f} / 100",
            f"Severity: {risk['risk_severity']}",
        )
    with c3:
        st.markdown(
            f"""
            <div class="pm-card">
                <div class="pm-kpi-label">Risk Category</div>
                <div style="margin-top:0.5rem;">{risk_badge_html(risk['risk_category'])}</div>
                <div class="pm-kpi-sub" style="margin-top:0.65rem;">Analyzed: {risk.get('analyzed_at', '')[:16]}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div class="pm-card">
            <div class="pm-kpi-label">Model Risk Explanation</div>
            <div style="font-size:0.95rem; color:#1F2937; margin-top:0.35rem;">{risk['explanation']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Charts: 5-dimension risk + SHAP factors
ch1, ch2 = st.columns(2)
with ch1:
    st.plotly_chart(chart_risk_dimensions(risk["risk_indicators"]), width="stretch")
with ch2:
    st.plotly_chart(chart_shap_factors(risk["contributing_factors"]), width="stretch")

# Corrective Recommendations
st.markdown('<div class="pm-section-title">Recommended Corrective Actions</div>', unsafe_allow_html=True)
for rec in risk["recommendations"]:
    badge_cls = (
        "pm-badge-high" if rec["priority"] == "High" else ("pm-badge-medium" if rec["priority"] == "Medium" else "pm-badge-low")
    )
    st.markdown(
        f"""
        <div class="pm-card">
            <span class="pm-badge {badge_cls}">{rec['priority']} Priority</span>
            &nbsp;<strong>{rec['risk_area']}</strong><br/>
            <span style="color:#6B7280; font-size:0.88rem;">Detected Trigger: {rec['trigger']}</span><br/>
            <div style="margin-top:0.35rem; color:#111827;"><b>Recommended Action:</b> {rec['action']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
