"""Reusable Plotly chart builders with warm, clean, executive styling."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


PALETTE = {
    "navy": "#2E5A88",
    "teal": "#0F766E",
    "amber": "#D97706",
    "crimson": "#B91C1C",
    "slate": "#64748B",
    "sage": "#15803D",
}


def _apply_layout(fig: go.Figure, title: str, height: int = 350) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#1F2937")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.85)",
        font=dict(color="#374151", size=12),
        margin=dict(l=24, r=24, t=48, b=32),
        height=height,
    )
    return fig


def chart_progress_comparison(projects_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing Actual Task Completion % vs ML-Estimated Progress %."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Actual Task Completion (%)",
            x=projects_df["name"],
            y=projects_df["actual_progress"],
            marker_color=PALETTE["slate"],
        )
    )
    fig.add_trace(
        go.Bar(
            name="ML-Estimated Progress (%)",
            x=projects_df["name"],
            y=projects_df["estimated_progress"],
            marker_color=PALETTE["navy"],
        )
    )
    fig.update_layout(barmode="group", yaxis=dict(range=[0, 105], title="Progress (%)"), xaxis_title="")
    return _apply_layout(fig, "Actual Completion vs ML-Estimated Progress")


def chart_risk_distribution(projects_df: pd.DataFrame) -> go.Figure:
    """Donut chart showing Low / Medium / High risk breakdown across portfolio."""
    counts = projects_df["risk_category"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0)
    fig = go.Figure(
        data=[
            go.Pie(
                labels=counts.index.tolist(),
                values=counts.values.tolist(),
                hole=0.52,
                marker=dict(colors=[PALETTE["sage"], PALETTE["amber"], PALETTE["crimson"]]),
                textinfo="label+value",
            )
        ]
    )
    return _apply_layout(fig, "Portfolio Risk Distribution")


def chart_project_status_counts(projects_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of project statuses."""
    counts = projects_df["status"].value_counts().reset_index()
    counts.columns = ["status", "count"]
    fig = px.bar(
        counts,
        x="count",
        y="status",
        orientation="h",
        color="status",
        color_discrete_map={
            "Active": PALETTE["teal"],
            "Completed": PALETTE["sage"],
            "At Risk": PALETTE["amber"],
            "Delayed": PALETTE["crimson"],
            "Planning": PALETTE["slate"],
        },
    )
    fig.update_layout(showlegend=False, xaxis_title="Projects", yaxis_title="")
    return _apply_layout(fig, "Projects by Operational Status", height=320)


def chart_delay_gauge(delay_probability: float) -> go.Figure:
    """Gauge indicator for ML-predicted delay probability."""
    pct = round(delay_probability * 100.0, 1)
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%"},
            title={"text": "Predicted Delay Probability"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#1F2937"},
                "steps": [
                    {"range": [0, 35], "color": "#DCFCE7"},
                    {"range": [35, 65], "color": "#FEF3C7"},
                    {"range": [65, 100], "color": "#FEE2E2"},
                ],
            },
        )
    )
    return _apply_layout(fig, "", height=280)


def chart_risk_dimensions(risk_indicators: Dict[str, Dict[str, Any]]) -> go.Figure:
    """Bar chart of the 5 risk dimensions (Schedule, Budget, Task, Milestone, Performance)."""
    dims = list(risk_indicators.keys())
    scores = [risk_indicators[d]["score"] for d in dims]
    colors = [
        PALETTE["crimson"] if s >= 65 else (PALETTE["amber"] if s >= 35 else PALETTE["teal"])
        for s in scores
    ]
    fig = go.Figure(
        go.Bar(
            x=scores,
            y=dims,
            orientation="h",
            marker_color=colors,
            text=[f"{s:.1f}" for s in scores],
            textposition="outside",
        )
    )
    fig.update_layout(xaxis=dict(range=[0, 110], title="Risk Exposure (0 - 100)"), yaxis_title="")
    return _apply_layout(fig, "Multi-Dimensional Risk Breakdown", height=330)


def chart_shap_factors(contributing_factors: List[Dict[str, Any]]) -> go.Figure:
    """Diverging horizontal bar chart of SHAP feature impacts on delay risk."""
    if not contributing_factors:
        return _apply_layout(go.Figure(), "Feature Contributions Unavailable", height=280)

    ordered = list(reversed(contributing_factors))
    labels = [f["label"] for f in ordered]
    impacts = [f["impact"] for f in ordered]
    colors = [PALETTE["crimson"] if val > 0 else PALETTE["teal"] for val in impacts]

    fig = go.Figure(
        go.Bar(
            x=impacts,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in impacts],
            textposition="outside",
        )
    )
    fig.update_layout(xaxis_title="SHAP Impact on Delay Risk (+ increases, - reduces)", yaxis_title="")
    return _apply_layout(fig, "Model Explainability: Top Contributing Factors", height=360)


def chart_confusion_matrix(cm: List[List[int]], title: str = "Confusion Matrix") -> go.Figure:
    """Annotated Plotly heatmap for binary classification confusion matrix."""
    labels = ["On-Track (0)", "Delayed / High Risk (1)"]
    fig = px.imshow(
        cm,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        aspect="equal",
    )
    fig.update_layout(xaxis_title="Predicted Label", yaxis_title="Actual Label", coloraxis_showscale=False)
    return _apply_layout(fig, title, height=340)


def chart_roc_curves(models_dict: Dict[str, Dict[str, Any]], title: str = "ROC Curve Comparison") -> go.Figure:
    """Overlay ROC curves for trained classification models."""
    fig = go.Figure()
    colors = [PALETTE["navy"], PALETTE["teal"], PALETTE["amber"]]
    for idx, (name, metrics) in enumerate(models_dict.items()):
        roc = metrics.get("roc_curve")
        if not roc:
            continue
        fig.add_trace(
            go.Scatter(
                x=roc["fpr"],
                y=roc["tpr"],
                mode="lines",
                name=f"{name} (AUC = {metrics['roc_auc']:.3f})",
                line=dict(width=2.5, color=colors[idx % len(colors)]),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Baseline",
            line=dict(dash="dash", color="#9CA3AF"),
        )
    )
    fig.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    return _apply_layout(fig, title, height=370)


def chart_feature_importance(feature_importance: Dict[str, float], title: str = "Top Feature Importances") -> go.Figure:
    """Horizontal bar chart of normalized model feature importances."""
    if not feature_importance:
        return _apply_layout(go.Figure(), title, height=300)
    items = list(reversed(list(feature_importance.items())))
    fig = go.Figure(
        go.Bar(
            x=[v for _, v in items],
            y=[k.replace("_", " ").title() for k, _ in items],
            orientation="h",
            marker_color=PALETTE["navy"],
        )
    )
    fig.update_layout(xaxis_title="Relative Importance", yaxis_title="")
    return _apply_layout(fig, title, height=380)
