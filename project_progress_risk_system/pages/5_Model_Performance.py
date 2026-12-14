"""Page 5: ML Model Performance, Calibration, MLOps Registry, and Live Drift Monitoring."""

from __future__ import annotations

import json
import pandas as pd
import streamlit as st

from config import (
    KAGGLE_EDA_SUMMARY_PATH,
    KAGGLE_METRICS_PATH,
    PROGRESS_METRICS_PATH,
    REAL_DATA_AUDIT_PATH,
    REAL_JIRA_SPRINT_SNAPSHOTS_PATH,
    RISK_METRICS_PATH,
    SIP_METRICS_PATH,
)
from database import db
from ml.monitoring.drift import evaluate_data_drift, get_model_registry
from utils.charts import (
    chart_calibration_curve,
    chart_confusion_matrix,
    chart_drift_psi,
    chart_feature_importance,
    chart_pr_curves,
    chart_roc_curves,
)
from utils.ui_theme import apply_page_theme, render_kpi_card


st.set_page_config(page_title="ML Model Performance & MLOps", page_icon="🧪", layout="wide")
apply_page_theme(
    "ML Model Performance & MLOps Monitoring",
    "Chronological & board-grouped real-world evaluation, PR-AUC & calibration curves, model registry, and live PSI/KS drift detection.",
)


def _load_json(path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


prog_metrics = _load_json(PROGRESS_METRICS_PATH)
risk_metrics = _load_json(RISK_METRICS_PATH)
sip_metrics = _load_json(SIP_METRICS_PATH)
kaggle_metrics = _load_json(KAGGLE_METRICS_PATH)
real_audit = _load_json(REAL_DATA_AUDIT_PATH)
kag_eda = _load_json(KAGGLE_EDA_SUMMARY_PATH)

st.markdown(
    """
    <div class="pm-banner-note">
        <b>Real-World Validation & Leakage Prevention:</b> Active Progress and Delay models are trained on
        <b>real historical Jira sprint snapshots</b> (<code>ma-pmo/jira-sprint-delivery</code>, CC-BY-4.0)
        using strict chronological hold-out testing (2012–2020 train vs 2020–2021 test) and 5-fold GroupKFold
        grouped by project board—zero future leakage and zero synthetic training records.
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Real-World Models (Progress, Delay & SiP)",
        "MLOps Registry & Data Drift",
        "Supplementary Kaggle Benchmarks",
        "Dataset Audits & Provenance",
    ]
)

with tab1:
    st.markdown('<div class="pm-section-title">Model 1: Real-World Project Progress Prediction</div>', unsafe_allow_html=True)
    if prog_metrics:
        sel_p = prog_metrics["selected_model"]
        sel_p_m = prog_metrics["models"][sel_p]
        k1, k2, k3 = st.columns(3)
        with k1:
            render_kpi_card("Selected Progress Model", sel_p, f"Source: {prog_metrics['data_source']}")
        with k2:
            render_kpi_card("Chronological Test R²", f"{sel_p_m['r2']:.4f}", f"GroupKFold CV R²: {sel_p_m['group_cv_r2_mean']:.4f}")
        with k3:
            render_kpi_card("Test MAE / RMSE", f"{sel_p_m['mae']:.2f}% / {sel_p_m['rmse']:.2f}%", f"Test rows: {prog_metrics['test_rows']:,}")

        prog_rows = [
            {
                "Algorithm": m_name,
                "Test MAE (%)": m_vals["mae"],
                "Test RMSE (%)": m_vals["rmse"],
                "Test R²": m_vals["r2"],
                "GroupKFold CV R²": m_vals["group_cv_r2_mean"],
            }
            for m_name, m_vals in prog_metrics["models"].items()
        ]
        st.dataframe(pd.DataFrame(prog_rows), width="stretch", hide_index=True)
        st.plotly_chart(
            chart_feature_importance(prog_metrics["feature_importance"], "Model 1: Top Progress Predictors"),
            width="stretch",
        )

    st.divider()
    st.markdown('<div class="pm-section-title">Model 2: Real-World Delay & Delivery Risk Prediction</div>', unsafe_allow_html=True)
    if risk_metrics:
        sel_r = risk_metrics["selected_model"]
        sel_r_m = risk_metrics["models"][sel_r]
        r1, r2, r3, r4 = st.columns(4)
        with r1:
            render_kpi_card("Selected Delay Model", sel_r, f"Tuned threshold: {risk_metrics['decision_threshold']:.2f}")
        with r2:
            render_kpi_card("ROC-AUC / PR-AUC", f"{sel_r_m['roc_auc']:.4f} / {sel_r_m['pr_auc']:.4f}", f"GroupCV AUC: {sel_r_m['group_cv_roc_auc']:.4f}")
        with r3:
            render_kpi_card("Recall / F1-Score", f"{sel_r_m['recall']:.4f} / {sel_r_m['f1']:.4f}", f"Precision: {sel_r_m['precision']:.4f}")
        with r4:
            render_kpi_card("Calibration (Brier)", f"{sel_r_m['brier_score']:.4f}", f"Test rows: {risk_metrics['test_rows']:,}")

        risk_rows = [
            {
                "Algorithm": m_name,
                "Threshold": m_vals["threshold"],
                "Accuracy": m_vals["accuracy"],
                "Precision": m_vals["precision"],
                "Recall": m_vals["recall"],
                "F1": m_vals["f1"],
                "ROC-AUC": m_vals["roc_auc"],
                "PR-AUC": m_vals["pr_auc"],
                "Brier": m_vals["brier_score"],
                "GroupCV AUC": m_vals["group_cv_roc_auc"],
            }
            for m_name, m_vals in risk_metrics["models"].items()
        ]
        st.dataframe(pd.DataFrame(risk_rows), width="stretch", hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                chart_roc_curves(risk_metrics["models"], "Model 2: Chronological Test ROC Curves"),
                width="stretch",
            )
        with c2:
            st.plotly_chart(
                chart_pr_curves(risk_metrics["models"], "Model 2: Precision-Recall Curves"),
                width="stretch",
            )
        c3, c4 = st.columns(2)
        with c3:
            st.plotly_chart(
                chart_confusion_matrix(sel_r_m["confusion_matrix"], f"Confusion Matrix — {sel_r}"),
                width="stretch",
            )
        with c4:
            st.plotly_chart(
                chart_calibration_curve(risk_metrics["models"], "Probability Calibration Reliability"),
                width="stretch",
            )

    if sip_metrics:
        st.divider()
        st.markdown('<div class="pm-section-title">Commercial Effort Overrun Model (Derek-Jones/SiP — 12,299 Tasks)</div>', unsafe_allow_html=True)
        st.caption(f"Evaluated on 4 unseen commercial projects ({sip_metrics['test_rows']:,} tasks). Selected: **{sip_metrics['selected_model']}**")
        sip_rows = [
            {
                "Algorithm": m_name,
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1": m["f1"],
                "ROC-AUC": m["roc_auc"],
                "PR-AUC": m["pr_auc"],
            }
            for m_name, m in sip_metrics["models"].items()
        ]
        st.dataframe(pd.DataFrame(sip_rows), width="stretch", hide_index=True)

with tab2:
    st.markdown('<div class="pm-section-title">Versioned Model Registry</div>', unsafe_allow_html=True)
    reg = get_model_registry()
    if reg:
        reg_rows = []
        for m_name, versions in reg.items():
            for entry in versions:
                reg_rows.append(
                    {
                        "Model": m_name,
                        "Version": entry["version"],
                        "Algorithm": entry["algorithm"],
                        "Dataset": entry["dataset_source"],
                        "Artifact": entry["artifact_path"],
                        "Registered At": entry["registered_at"][:19],
                    }
                )
        st.dataframe(pd.DataFrame(reg_rows), width="stretch", hide_index=True)
    else:
        st.info("No registered model versions found.")

    st.divider()
    st.markdown('<div class="pm-section-title">Data Drift Monitoring (PSI & Kolmogorov-Smirnov)</div>', unsafe_allow_html=True)
    drift_source = st.radio(
        "Compare Training Baseline Against:",
        options=["Live SQLite Prediction Logs", "Chronological 2020–2021 Jira Test Cohort"],
        horizontal=True,
    )
    drift_df = pd.DataFrame()
    if drift_source == "Live SQLite Prediction Logs":
        preds = db.list_all_predictions(limit=500)
        parsed = []
        for p in preds:
            try:
                payload = json.loads(p.get("feature_payload_json") or "{}")
                if payload:
                    parsed.append(payload)
            except Exception:
                continue
        if parsed:
            drift_df = pd.DataFrame(parsed)
    elif REAL_JIRA_SPRINT_SNAPSHOTS_PATH.exists():
        all_jira = pd.read_parquet(REAL_JIRA_SPRINT_SNAPSHOTS_PATH)
        drift_df = all_jira[all_jira["split"] == "test"]

    if drift_df.empty or len(drift_df) < 3:
        st.info("At least 3 prediction records are required to compute statistical KS/PSI drift. Run predictions on projects or switch to the 2020–2021 Jira cohort.")
    else:
        drift_report = evaluate_data_drift(drift_df)
        if drift_report.get("available"):
            d1, d2, d3 = st.columns(3)
            with d1:
                render_kpi_card("Baseline Sample Size", f"{drift_report['baseline_sample_size']:,}", "Training distribution")
            with d2:
                render_kpi_card("Current Cohort Size", f"{drift_report['current_sample_size']:,}", drift_source)
            with d3:
                render_kpi_card("Features Shifted / Drifted", str(drift_report["drifted_count"]), f"Out of {drift_report['features_checked']} checked")

            st.plotly_chart(chart_drift_psi(drift_report["feature_reports"]), width="stretch")
            st.dataframe(pd.DataFrame(drift_report["feature_reports"]), width="stretch", hide_index=True)

with tab3:
    if not kaggle_metrics:
        st.info("Supplementary Kaggle benchmark metrics not generated.")
    else:
        st.caption("Clearly separated simulated/synthetic multi-industry benchmarks (never mixed with real-world Jira accuracy).")
        for key in ("project_risk_benchmark", "sprint_risk_benchmark"):
            if key in kaggle_metrics:
                b = kaggle_metrics[key]
                st.markdown(f"### {b['label']}")
                rows = [
                    {"Algorithm": m_name, "Accuracy": m["accuracy"], "Precision": m["precision"], "Recall": m["recall"], "F1": m["f1"], "ROC-AUC": m["roc_auc"]}
                    for m_name, m in b["models"].items()
                ]
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

with tab4:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Real-World Dataset Audit")
        if real_audit:
            st.json(real_audit)
    with c2:
        st.markdown("### Supplementary Kaggle EDA")
        if kag_eda:
            st.json(kag_eda)
