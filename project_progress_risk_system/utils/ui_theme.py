"""Shared Streamlit UI styling, layout helpers, and warm minimal design components."""

from __future__ import annotations

import streamlit as st


CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #F7F5F0;
        color: #1F2937;
    }
    section[data-testid="stSidebar"] {
        background-color: #EFECE4;
        border-right: 1px solid #E2DDD2;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1280px;
    }
    .pm-card {
        background-color: #FFFFFF;
        border: 1px solid #E6E2D8;
        border-radius: 14px;
        padding: 1.15rem 1.3rem;
        box-shadow: 0 1px 3px rgba(31, 41, 55, 0.04);
        margin-bottom: 0.85rem;
    }
    .pm-kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #6B7280;
        margin-bottom: 0.25rem;
    }
    .pm-kpi-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #111827;
        line-height: 1.2;
    }
    .pm-kpi-sub {
        font-size: 0.8rem;
        color: #6B7280;
        margin-top: 0.25rem;
    }
    .pm-badge {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .pm-badge-low { background: #E6F4EA; color: #137333; }
    .pm-badge-medium { background: #FEF3C7; color: #92400E; }
    .pm-badge-high { background: #FEE2E2; color: #991B1B; }
    .pm-badge-info { background: #E0ECFA; color: #1E40AF; }
    .pm-section-title {
        font-size: 1.12rem;
        font-weight: 650;
        color: #1F2937;
        margin-top: 0.5rem;
        margin-bottom: 0.65rem;
    }
    .pm-banner-note {
        background-color: #FFFBEB;
        border: 1px solid #FDE68A;
        border-left: 4px solid #D97706;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        color: #78350F;
        font-size: 0.9rem;
        margin-bottom: 1rem;
    }
</style>
"""


def apply_page_theme(page_title: str, subtitle: str = "") -> None:
    """Apply consistent warm minimal CSS, page header, and sidebar branding."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    with st.sidebar:
        st.markdown("### Project Intelligence")
        st.caption("ML Progress Estimation & Risk Analytics")
        st.divider()

    st.markdown(f"## {page_title}")
    if subtitle:
        st.caption(subtitle)


def render_kpi_card(label: str, value: str, subtitle: str = "") -> None:
    """Render a rounded white KPI card."""
    sub_html = f'<div class="pm-kpi-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="pm-card">
            <div class="pm-kpi-label">{label}</div>
            <div class="pm-kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def risk_badge_html(risk_category: str) -> str:
    """Return styled pill badge HTML for Low / Medium / High risk."""
    mapping = {
        "Low": "pm-badge-low",
        "Medium": "pm-badge-medium",
        "High": "pm-badge-high",
        "Critical": "pm-badge-high",
    }
    cls = mapping.get(risk_category, "pm-badge-info")
    return f'<span class="pm-badge {cls}">{risk_category} Risk</span>'
