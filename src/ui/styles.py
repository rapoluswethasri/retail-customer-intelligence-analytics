"""Modern white-and-green SaaS CSS theme injected into Streamlit."""

from __future__ import annotations

from config import COLORS

CUSTOM_CSS = f"""
<style>
    /* Clean page spacing and crisp white canvas */
    .stApp {{
        background-color: {COLORS["bg"]};
        color: {COLORS["slate"]};
    }}
    .block-container {{
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        padding-left: 1.85rem;
        padding-right: 1.85rem;
        max-width: 1440px;
    }}

    /* Subtle sage sidebar styling */
    section[data-testid="stSidebar"] {{
        background-color: {COLORS["surface"]};
        border-right: 1px solid {COLORS["border"]};
    }}
    section[data-testid="stSidebar"] .block-container {{
        padding-top: 1.1rem;
    }}
    /* Allow long sidebar nav labels to wrap cleanly without widening sidebar */
    section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] {{
        align-items: flex-start;
        padding-top: 0.34rem;
        padding-bottom: 0.34rem;
    }}
    section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] span,
    section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] p {{
        white-space: normal;
        overflow: visible;
        text-overflow: unset;
        line-height: 1.25;
        overflow-wrap: break-word;
    }}
    section[data-testid="stSidebar"] [data-testid="stSidebarNavLink"] span[data-testid="stIconEmoji"] {{
        flex-shrink: 0;
    }}

    /* Brand mark in sidebar */
    .rip-brand {{
        padding: 0.25rem 0 0.85rem 0;
        border-bottom: 1px solid {COLORS["border"]};
        margin-bottom: 0.85rem;
    }}
    .rip-brand-title {{
        font-size: 1.05rem;
        font-weight: 700;
        color: {COLORS["primary_dark"]};
        letter-spacing: -0.01em;
        margin: 0;
        line-height: 1.25;
    }}
    .rip-brand-sub {{
        font-size: 0.72rem;
        color: {COLORS["muted"]};
        margin: 0.15rem 0 0 0;
    }}
    .rip-badge {{
        display: inline-block;
        margin-top: 0.5rem;
        padding: 0.18rem 0.55rem;
        font-size: 0.70rem;
        font-weight: 600;
        color: {COLORS["primary"]};
        background-color: {COLORS["accent_pale"]};
        border: 1px solid #BBF7D0;
        border-radius: 999px;
    }}

    /* Page header */
    .rip-page-header {{
        margin-bottom: 1.0rem;
        padding-bottom: 0.75rem;
        border-bottom: 1px solid {COLORS["border"]};
    }}
    .rip-page-title {{
        font-size: 1.65rem;
        font-weight: 700;
        color: {COLORS["slate"]};
        letter-spacing: -0.02em;
        margin: 0;
        line-height: 1.2;
    }}
    .rip-page-subtitle {{
        font-size: 0.86rem;
        color: {COLORS["muted"]};
        margin: 0.25rem 0 0 0;
    }}

    /* KPI Cards & Equal-Height Responsive Grid */
    .rip-kpi-grid {{
        display: grid;
        grid-template-columns: repeat(var(--rip-kpi-cols, 5), minmax(0, 1fr));
        gap: 0.75rem;
        align-items: stretch;
        margin-bottom: 0.65rem;
    }}
    .rip-kpi-grid.compact-row {{
        margin-bottom: 0.75rem;
    }}
    .rip-kpi-card {{
        background-color: {COLORS["bg"]};
        border: 1px solid {COLORS["border"]};
        border-top: 3px solid {COLORS["primary"]};
        border-radius: 10px;
        padding: 0.85rem 0.9rem;
        box-shadow: 0 1px 2px rgba(6, 78, 59, 0.04);
        min-height: 112px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        gap: 0.2rem;
    }}
    .rip-kpi-grid .rip-kpi-card {{
        height: 100%;
    }}
    .rip-kpi-card.compact {{
        border-top: 2px solid {COLORS["teal"]};
        background-color: {COLORS["surface"]};
        padding: 0.7rem 0.9rem;
        min-height: 88px;
    }}
    .rip-kpi-card.warning {{
        border-top: 3px solid {COLORS["amber"]};
    }}
    .rip-kpi-card.danger {{
        border-top: 3px solid {COLORS["coral"]};
    }}
    .rip-kpi-label {{
        font-size: 0.68rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        color: {COLORS["muted"]};
        margin-bottom: 0.15rem;
        line-height: 1.25;
        overflow-wrap: break-word;
    }}
    .rip-kpi-value {{
        font-size: 1.48rem;
        font-weight: 700;
        color: {COLORS["primary_dark"]};
        letter-spacing: -0.02em;
        line-height: 1.2;
        overflow-wrap: break-word;
    }}
    .rip-kpi-card.compact .rip-kpi-value {{
        font-size: 1.22rem;
    }}
    .rip-kpi-card.warning .rip-kpi-value {{
        color: #92400E;
    }}
    .rip-kpi-card.danger .rip-kpi-value {{
        color: #991B1B;
    }}
    .rip-kpi-sub {{
        font-size: 0.73rem;
        color: {COLORS["slate_mid"]};
        margin-top: 0.15rem;
        line-height: 1.32;
        overflow-wrap: break-word;
    }}
    @media (max-width: 1100px) {{
        .rip-kpi-grid {{
            grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
        }}
    }}
    @media (max-width: 640px) {{
        .rip-kpi-grid {{
            grid-template-columns: 1fr;
        }}
    }}

    /* Disclosure / Callout Banners & Equal-Height Pair Grid */
    .rip-banner-grid {{
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.75rem;
        align-items: stretch;
        margin-bottom: 0.85rem;
    }}
    .rip-banner {{
        background-color: {COLORS["surface"]};
        border: 1px solid {COLORS["border"]};
        border-left: 4px solid {COLORS["primary"]};
        border-radius: 8px;
        padding: 0.65rem 0.9rem;
        font-size: 0.81rem;
        color: {COLORS["slate_mid"]};
        margin-bottom: 0.85rem;
        line-height: 1.42;
        min-height: 68px;
        display: flex;
        align-items: center;
    }}
    .rip-banner-grid .rip-banner {{
        margin-bottom: 0;
        height: 100%;
        min-height: 76px;
    }}
    .rip-banner.amber {{
        background-color: #FFFBEB;
        border-color: #FDE68A;
        border-left-color: {COLORS["amber"]};
        color: #78350F;
    }}
    .rip-banner.info {{
        background-color: {COLORS["surface"]};
        border-color: {COLORS["border"]};
        border-left-color: {COLORS["teal"]};
        color: {COLORS["slate_mid"]};
    }}
    @media (max-width: 900px) {{
        .rip-banner-grid {{
            grid-template-columns: 1fr;
        }}
    }}

    /* Section Headers */
    .rip-section-title {{
        font-size: 1.02rem;
        font-weight: 700;
        color: {COLORS["slate"]};
        margin: 0.65rem 0 0.2rem 0;
    }}
    .rip-section-caption {{
        font-size: 0.78rem;
        color: {COLORS["muted"]};
        margin: 0 0 0.5rem 0;
    }}

    /* Status chips */
    .rip-chip {{
        display: inline-block;
        padding: 0.16rem 0.55rem;
        font-size: 0.72rem;
        font-weight: 600;
        border-radius: 999px;
        margin-right: 0.35rem;
        border: 1px solid {COLORS["border"]};
        background-color: {COLORS["surface"]};
        color: {COLORS["primary_dark"]};
    }}
    .rip-chip.amber {{
        background-color: #FEF3C7;
        border-color: #FDE68A;
        color: #92400E;
    }}
    .rip-chip.emerald {{
        background-color: {COLORS["accent_pale"]};
        border-color: #BBF7D0;
        color: {COLORS["primary_dark"]};
    }}

    /* Empty state card */
    .rip-empty-state {{
        background-color: {COLORS["surface"]};
        border: 1px dashed #B7CFC0;
        border-radius: 12px;
        padding: 2.2rem 1.5rem;
        text-align: center;
        margin: 1.2rem 0;
    }}
    .rip-empty-title {{
        font-size: 1.05rem;
        font-weight: 700;
        color: {COLORS["slate"]};
        margin-bottom: 0.35rem;
    }}
    .rip-empty-text {{
        font-size: 0.85rem;
        color: {COLORS["muted"]};
    }}

    /* Soften expander borders */
    div[data-testid="stExpander"] {{
        border: 1px solid {COLORS["border"]};
        border-radius: 10px;
        background-color: {COLORS["bg"]};
    }}

    /* Compact filter caption */
    .rip-filter-count {{
        font-size: 0.78rem;
        color: {COLORS["slate_mid"]};
        background-color: {COLORS["surface"]};
        border: 1px solid {COLORS["border"]};
        border-radius: 6px;
        padding: 0.32rem 0.65rem;
        display: inline-block;
        margin-bottom: 0.5rem;
    }}
</style>
"""
