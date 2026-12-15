"""Shared Streamlit UI styling, layout helpers, and warm modern SaaS design components."""

from __future__ import annotations

import streamlit as st


ACCENT_STYLES = {
    "navy": ("#2E5A88", "#F4F8FC"),
    "teal": ("#0F766E", "#F1FAF7"),
    "amber": ("#D97706", "#FFFBF0"),
    "coral": ("#B91C1C", "#FEF5F5"),
    "indigo": ("#4338CA", "#F5F5FE"),
}


CUSTOM_CSS = """
<style>
    .stApp {
        background: linear-gradient(180deg, #F6F3EC 0%, #FAF8F4 100%);
        color: #1F2937;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #EDE8DC 0%, #F4F0E7 100%);
        border-right: 1px solid #DFD9CA;
    }
    .block-container {
        padding-top: 1.65rem;
        padding-bottom: 3rem;
        max-width: 1280px;
    }
    .pm-hero {
        background: linear-gradient(135deg, #1B365D 0%, #2E5A88 58%, #0F766E 100%);
        color: #FFFFFF;
        padding: 1.45rem 1.75rem;
        border-radius: 16px;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 22px rgba(27, 54, 93, 0.14);
    }
    .pm-hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.28);
        color: #F8FAFC;
        padding: 0.18rem 0.65rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        margin-bottom: 0.45rem;
    }
    .pm-hero-title {
        font-size: 1.65rem;
        font-weight: 750;
        line-height: 1.25;
        margin: 0;
        color: #FFFFFF;
    }
    .pm-hero-sub {
        font-size: 0.92rem;
        color: #E2E8F0;
        margin-top: 0.35rem;
        margin-bottom: 0;
    }
    .pm-card {
        background-color: #FFFFFF;
        border: 1px solid #E6E1D5;
        border-radius: 14px;
        padding: 1.15rem 1.3rem;
        box-shadow: 0 2px 8px rgba(31, 41, 55, 0.045);
        margin-bottom: 0.85rem;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .pm-card:hover {
        box-shadow: 0 6px 16px rgba(31, 41, 55, 0.08);
    }
    .pm-kpi-label {
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #4B5563;
        margin-bottom: 0.3rem;
    }
    .pm-kpi-value {
        font-size: 1.8rem;
        font-weight: 750;
        color: #0F172A;
        line-height: 1.18;
    }
    .pm-kpi-sub {
        font-size: 0.8rem;
        color: #6B7280;
        margin-top: 0.3rem;
    }
    .pm-badge {
        display: inline-block;
        padding: 0.24rem 0.72rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 650;
    }
    .pm-badge-low { background: #DCFCE7; color: #166534; border: 1px solid #BBF7D0; }
    .pm-badge-medium { background: #FEF3C7; color: #92400E; border: 1px solid #FDE68A; }
    .pm-badge-high { background: #FEE2E2; color: #991B1B; border: 1px solid #FECACA; }
    .pm-badge-info { background: #DBEAFE; color: #1E40AF; border: 1px solid #BFDBFE; }
    .pm-section-title {
        font-size: 1.12rem;
        font-weight: 700;
        color: #1E293B;
        border-left: 4px solid #2E5A88;
        padding-left: 0.6rem;
        margin-top: 0.65rem;
        margin-bottom: 0.75rem;
    }
    .pm-banner-note {
        background: linear-gradient(90deg, #FFFBEB 0%, #FEF7E0 100%);
        border: 1px solid #FDE68A;
        border-left: 4px solid #D97706;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        color: #78350F;
        font-size: 0.9rem;
        margin-bottom: 1rem;
    }
    .pm-sidebar-brand {
        background: linear-gradient(135deg, #1B365D 0%, #0F766E 100%);
        color: #FFFFFF;
        padding: 0.85rem 1rem;
        border-radius: 12px;
        margin-bottom: 0.75rem;
    }
    a[data-testid="stPageLink-NavLink"] {
        background-color: #FFFFFF !important;
        border: 1px solid #DDD6C7 !important;
        border-radius: 10px !important;
        padding: 0.45rem 0.75rem !important;
        transition: all 0.15s ease !important;
    }
    a[data-testid="stPageLink-NavLink"]:hover {
        border-color: #2E5A88 !important;
        background-color: #F0F6FC !important;
    }
</style>
"""


def apply_page_theme(page_title: str, subtitle: str = "", badge: str = "Project Intelligence Platform") -> None:
    """Apply cohesive warm SaaS CSS, gradient hero header, and sidebar branding."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    with st.sidebar:
        st.markdown(
            """
            <div class="pm-sidebar-brand">
                <div style="font-weight:700; font-size:1.02rem;">Project Intelligence</div>
                <div style="font-size:0.78rem; color:#DCE7F3;">Real-World ML &amp; Risk Engine</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    sub_html = f'<p class="pm-hero-sub">{subtitle}</p>' if subtitle else ""
    st.markdown(
        f"""
        <div class="pm-hero">
            <div class="pm-hero-badge">{badge}</div>
            <h2 class="pm-hero-title">{page_title}</h2>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str = "", accent: str = "navy") -> None:
    """Render a rounded KPI card with a tasteful colored top accent and soft tint."""
    border_color, bg_tint = ACCENT_STYLES.get(accent, ACCENT_STYLES["navy"])
    sub_html = f'<div class="pm-kpi-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="pm-card" style="border-top: 3.5px solid {border_color}; background: linear-gradient(180deg, {bg_tint} 0%, #FFFFFF 55%);">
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
