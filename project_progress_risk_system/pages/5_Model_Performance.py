"""Page 5: ML Model Performance, Evaluation Metrics, Kaggle Benchmarks, and EDA Statistics."""

from __future__ import annotations

import json
import pandas as pd
import streamlit as st

from config import (
    EDA_SUMMARY_PATH,
    KAGGLE_EDA_SUMMARY_PATH,
    KAGGLE_METRICS_PATH,
    PROGRESS_METRICS_PATH,
    RISK_METRICS_PATH,
)
from utils.charts import chart_confusion_matrix, chart_feature_importance, chart_roc_curves
from utils.ui_theme import apply_page_theme, render_kpi_card


st.set_page_config(page_title="ML Model Performance", page_icon="🧪", layout="wide")
apply_page_theme(
    "ML Model Performance & Validation",
    "Offline training & hold-out validation metrics across Objective A, Objective B, and real Kaggle benchmarks.",
)


def _load_json(path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


prog_metrics = _load_json(PROGRESS_METRICS_PATH)
risk_metrics = _load_json(RISK_METRICS_PATH)
kaggle_metrics = _load_json(KAGGLE_METRICS_PATH)
syn_eda = _load_json(EDA_SUMMARY_PATH)
kag_eda = _load_json(KAGGLE_EDA_SUMMARY_PATH)

st.markdown(
    """
    <div class="pm-banner-note">
        <b>Methodology & Data Transparency:</b> Training metrics below reflect offline hold-out test splits
        and cross-validation on training datasets — separate from individual live project predictions.
        Canonical app models are trained on labeled synthetic project-schema records, while the Kaggle Benchmarks tab
        reports validation on external Kaggle datasets (4,000-project risk dataset & 15,000-sprint delivery dataset).
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(
    [
        "Canonical App Models (Objectives A & B)",
        "Kaggle Dataset Benchmarks",
        "Training Dataset & EDA Statistics",
    ]
)

with tab1:
    st.markdown('<div class="pm-section-title">Objective A: Project Progress Estimation (Regression)</div>', unsafe_allow_html=True)
    if prog_metrics:
        k1, k2, k3 = st.columns(3)
        sel_p = prog_metrics["selected_model"]
        sel_p_m = prog_metrics["models"][sel_p]
        with k1:
            render_kpi_card("Selected Progress Model", sel_p, f"Data source: {prog_metrics['data_source']}")
        with k2:
            render_kpi_card("Test R² / CV R²", f"{sel_p_m['r2']:.4f}", f"5-fold CV R²: {sel_p_m['cv_r2_mean']:.4f}")
        with k3:
            render_kpi_card("Test MAE / RMSE", f"{sel_p_m['mae']:.2f}% / {sel_p_m['rmse']:.2f}%", f"Test rows: {prog_metrics['test_rows']}")

        prog_rows = [
            {
                "Algorithm": m_name,
                "MAE": m_vals["mae"],
                "RMSE": m_vals["rmse"],
                "R² Score": m_vals["r2"],
                "5-Fold CV R²": m_vals["cv_r2_mean"],
            }
            for m_name, m_vals in prog_metrics["models"].items()
        ]
        st.dataframe(pd.DataFrame(prog_rows), width="stretch", hide_index=True)
        st.plotly_chart(
            chart_feature_importance(prog_metrics["feature_importance"], "Objective A: Top Progress Predictors"),
            width="stretch",
        )
    else:
        st.warning("Progress model metrics file not found. Run `python -m ml.train_progress`.")

    st.divider()
    st.markdown('<div class="pm-section-title">Objective B: Delay & Risk Classification</div>', unsafe_allow_html=True)
    if risk_metrics:
        sel_r = risk_metrics["selected_model"]
        sel_r_m = risk_metrics["models"][sel_r]
        r1, r2, r3, r4 = st.columns(4)
        with r1:
            render_kpi_card("Selected Risk Classifier", sel_r, "Recall-prioritized selection")
        with r2:
            render_kpi_card("Recall (High-Risk)", f"{sel_r_m['recall']:.4f}", f"Precision: {sel_r_m['precision']:.4f}")
        with r3:
            render_kpi_card("ROC-AUC / F1", f"{sel_r_m['roc_auc']:.4f}", f"F1-Score: {sel_r_m['f1']:.4f}")
        with r4:
            render_kpi_card("5-Fold CV ROC-AUC", f"{sel_r_m['cv_roc_auc']:.4f}", f"Accuracy: {sel_r_m['accuracy']:.4f}")

        risk_rows = [
            {
                "Algorithm": m_name,
                "Accuracy": m_vals["accuracy"],
                "Precision": m_vals["precision"],
                "Recall": m_vals["recall"],
                "F1-Score": m_vals["f1"],
                "ROC-AUC": m_vals["roc_auc"],
                "CV ROC-AUC": m_vals["cv_roc_auc"],
            }
            for m_name, m_vals in risk_metrics["models"].items()
        ]
        st.dataframe(pd.DataFrame(risk_rows), width="stretch", hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                chart_confusion_matrix(sel_r_m["confusion_matrix"], f"Confusion Matrix — {sel_r}"),
                width="stretch",
            )
        with c2:
            st.plotly_chart(
                chart_roc_curves(risk_metrics["models"], "Objective B: ROC Curve Comparison"),
                width="stretch",
            )
        st.plotly_chart(
            chart_feature_importance(risk_metrics["feature_importance"], "Objective B: Top Delay Risk Drivers"),
            width="stretch",
        )

with tab2:
    if not kaggle_metrics:
        st.info("Kaggle benchmark metrics not generated yet. Run `ml.train_progress` and `ml.train_risk`.")
    else:
        if "project_risk_benchmark" in kaggle_metrics:
            pm = kaggle_metrics["project_risk_benchmark"]
            st.markdown(f"### 1. {pm['label']}")
            st.caption(f"Kaggle Source: `{pm['kaggle_slug']}` | Rows: {pm['dataset_rows']:,} | Target: {pm['target']} | Selected: **{pm['selected_model']}**")
            pm_rows = [
                {
                    "Algorithm": m_name,
                    "Accuracy": m["accuracy"],
                    "Precision": m["precision"],
                    "Recall": m["recall"],
                    "F1-Score": m["f1"],
                    "ROC-AUC": m["roc_auc"],
                }
                for m_name, m in pm["models"].items()
            ]
            st.dataframe(pd.DataFrame(pm_rows), width="stretch", hide_index=True)
            k_c1, k_c2 = st.columns(2)
            with k_c1:
                st.plotly_chart(
                    chart_roc_curves(pm["models"], "Kaggle Project Risk — ROC Curves"),
                    width="stretch",
                )
            with k_c2:
                st.plotly_chart(
                    chart_feature_importance(pm["feature_importance"], "Kaggle Project Risk — Top Predictors"),
                    width="stretch",
                )

        if "sprint_risk_benchmark" in kaggle_metrics:
            sp = kaggle_metrics["sprint_risk_benchmark"]
            st.divider()
            st.markdown(f"### 2. {sp['label']}")
            st.caption(f"Kaggle Source: `{sp['kaggle_slug']}` | Rows: {sp['dataset_rows']:,} | Target: {sp['target']} (leak-free pre-sprint features)")
            sp_rows = [
                {
                    "Algorithm": m_name,
                    "Accuracy": m["accuracy"],
                    "Precision": m["precision"],
                    "Recall": m["recall"],
                    "F1-Score": m["f1"],
                    "ROC-AUC": m["roc_auc"],
                }
                for m_name, m in sp["models"].items()
            ]
            st.dataframe(pd.DataFrame(sp_rows), width="stretch", hide_index=True)
            st.plotly_chart(
                chart_roc_curves(sp["models"], "Kaggle Agile Sprint Delivery Risk — ROC Curves"),
                width="stretch",
            )

        if "sprint_progress_benchmark" in kaggle_metrics:
            sp_reg = kaggle_metrics["sprint_progress_benchmark"]
            st.divider()
            st.markdown("### 3. Kaggle Agile Sprint Completion Regression (15,000 sprints)")
            st.caption(f"Target: `{sp_reg['target']}` | Selected: **{sp_reg['selected_model']}**")
            reg_rows = [
                {"Algorithm": m_name, "MAE (%)": m["mae"], "RMSE (%)": m["rmse"], "R² Score": m["r2"]}
                for m_name, m in sp_reg["models"].items()
            ]
            st.dataframe(pd.DataFrame(reg_rows), width="stretch", hide_index=True)

with tab3:
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("### Canonical Synthetic Dataset EDA")
        if syn_eda:
            st.json(syn_eda)
        else:
            st.caption("EDA summary not found.")
    with col_b:
        st.markdown("### Kaggle Datasets EDA")
        if kag_eda:
            st.json(kag_eda)
        else:
            st.caption("Kaggle EDA summary not found.")
