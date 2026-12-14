"""Page 8: Interactive What-If Scenario Simulator."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from database.db import list_projects
from scenario_simulation.simulator import run_what_if_simulation
from services.project_service import get_project_full_detail
from utils.charts import chart_what_if_comparison
from utils.ui_theme import apply_page_theme, render_kpi_card


st.set_page_config(page_title="What-If Simulation", page_icon="🎛️", layout="wide")
apply_page_theme(
    "What-If Scenario Simulation",
    "Test hypothetical schedule extensions, resource reallocations, budget adjustments, and task/milestone completions against live ML models.",
)

projects = list_projects()
if not projects:
    st.info("No projects in database yet. Upload or create a project first.")
    st.stop()

pmap = {f"#{p['id']} — {p['name']}": p["id"] for p in projects}
sel_label = st.selectbox("Select Project to Simulate", options=list(pmap.keys()))
sel_id = pmap[sel_label]
detail = get_project_full_detail(sel_id)
if not detail:
    st.error("Could not load project.")
    st.stop()

live = detail["live_metrics"]
base_res_pct = int(round(float(live["resource_utilization"]) * 100)) if live.get("resource_utilization") else 78

st.markdown('<div class="pm-section-title">Adjust Hypothetical Scenario Parameters</div>', unsafe_allow_html=True)
c1, c2 = st.columns(2)
with c1:
    extend_days = st.slider("Extend / Compress Deadline (Days)", min_value=-60, max_value=180, value=30, step=5)
    res_pct = st.slider("Target Resource Utilization (%)", min_value=30, max_value=130, value=base_res_pct, step=2)
    budget_adj = st.number_input("Budget Adjustment ($)", value=0.0, step=10000.0)
with c2:
    max_over = max(0, int(live.get("overdue_tasks") or 0))
    complete_over = st.slider(
        "Complete Overdue Tasks",
        min_value=0,
        max_value=max(1, max_over),
        value=min(1, max_over),
        disabled=(max_over == 0),
    )
    max_dms = max(0, int(live.get("delayed_milestones") or 0))
    complete_ms = st.slider(
        "Complete Delayed Milestones",
        min_value=0,
        max_value=max(1, max_dms),
        value=min(1, max_dms),
        disabled=(max_dms == 0),
    )

sim = run_what_if_simulation(
    base_project_input=live,
    extend_deadline_days=extend_days,
    new_resource_utilization=round(res_pct / 100.0, 3),
    budget_adjustment=budget_adj,
    complete_overdue_tasks=complete_over if max_over > 0 else 0,
    complete_delayed_milestones=complete_ms if max_dms > 0 else 0,
)

if not sim.get("success"):
    st.error(sim.get("error", "Simulation failed."))
    st.stop()

st.warning(f"**Scenario Notice:** {sim['disclaimer']}")

orig = sim["original"]
sim_out = sim["simulated"]
deltas = sim["deltas"]

k1, k2, k3, k4 = st.columns(4)
with k1:
    render_kpi_card(
        "ML Progress (Sim vs Orig)",
        f"{sim_out['estimated_progress']:.1f}%",
        f"Baseline: {orig['estimated_progress']:.1f}% ({deltas['estimated_progress_delta']:+.2f} pp)",
    )
with k2:
    render_kpi_card(
        "Delay Prob (Sim vs Orig)",
        f"{sim_out['delay_probability_pct']:.1f}%",
        f"Baseline: {orig['delay_probability_pct']:.1f}% ({deltas['delay_probability_delta_pct']:+.2f} pp)",
    )
with k3:
    render_kpi_card(
        "Risk Score (Sim vs Orig)",
        f"{sim_out['overall_risk_score']:.1f} / 100",
        f"Baseline: {orig['overall_risk_score']:.1f} ({deltas['overall_risk_score_delta']:+.1f})",
    )
with k4:
    render_kpi_card("Risk Category Shift", deltas["risk_category_shift"], "Hypothetical response")

st.plotly_chart(chart_what_if_comparison(orig, sim_out), width="stretch")

st.markdown("**Assumptions Modified & Model Response**")
for item in sim["assumptions_changed"]:
    st.write(f"- {item}")
st.info(sim["explanation"])

dim_compare = pd.DataFrame(
    [
        {
            "Dimension": dim,
            "Original Score": orig["risk_indicators"][dim]["score"],
            "Simulated Score": sim_out["risk_indicators"][dim]["score"],
            "Delta": round(sim_out["risk_indicators"][dim]["score"] - orig["risk_indicators"][dim]["score"], 1),
        }
        for dim in orig["risk_indicators"]
    ]
)
st.dataframe(dim_compare, width="stretch", hide_index=True)
