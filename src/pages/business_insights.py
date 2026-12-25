"""Page 6: Business Insights & Recommendations (Rule-Based Diagnostics)."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from config import (
    COLORS,
    DB_PATH,
    DEFAULT_INSIGHT_THRESHOLDS,
    EXCLUSION_CANCELLATION_DISCLOSURE,
    HISTORICAL_REVENUE_DISCLOSURE,
)
from src.analytics import insights
from src.ui.charts import fig_insight_status_summary, fig_threshold_comparison
from src.ui.components import (
    PLOTLY_CONFIG,
    format_scope_subtitle,
    render_disclosure_banner,
    render_empty_state,
    render_export_toolbar,
    render_filter_count_badge,
    render_kpi_card,
    render_page_header,
    render_partial_month_notice,
    render_section_header,
)
from src.ui.state import (
    ActiveFilters,
    cached_cohort_result,
    cached_filter_options,
    cached_metrics_bundle,
    cached_rfm_result,
)
from src.utils.formatting import format_int

_STATUS_BORDER_COLORS: dict[str, str] = {
    "Warning": COLORS["amber"],
    "Info": COLORS["teal"],
    "Healthy": COLORS["primary"],
    "Skipped": "#94A3B8",
}

_STATUS_BADGE_STYLES: dict[str, tuple[str, str, str]] = {
    # (background, border, text)
    "Warning": ("#FEF3C7", "#FDE68A", "#92400E"),
    "Info": ("#CCFBF1", "#99F6E4", "#115E59"),
    "Healthy": (COLORS["accent_pale"], "#BBF7D0", COLORS["primary_dark"]),
    "Skipped": ("#F1F5F9", "#CBD5E1", "#475569"),
}

_PAGE6_SCOPED_CSS = f"""
<style>
    .rip-insight-card {{
        background-color: {COLORS["bg"]};
        border: 1px solid {COLORS["border"]};
        border-radius: 10px;
        padding: 0.9rem 1.05rem;
        margin-bottom: 0.45rem;
        box-shadow: 0 1px 2px rgba(6, 78, 59, 0.04);
    }}
    .rip-insight-meta {{
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.35rem;
        margin-bottom: 0.42rem;
    }}
    .rip-status-pill {{
        display: inline-block;
        padding: 0.14rem 0.55rem;
        font-size: 0.70rem;
        font-weight: 700;
        border-radius: 999px;
        border: 1px solid transparent;
    }}
    .rip-insight-title {{
        font-size: 0.96rem;
        font-weight: 700;
        color: {COLORS["slate"]};
        margin: 0 0 0.15rem 0;
        line-height: 1.3;
    }}
    .rip-insight-headline {{
        font-size: 0.84rem;
        font-weight: 600;
        color: {COLORS["primary_dark"]};
        margin: 0 0 0.6rem 0;
        line-height: 1.35;
    }}
    .rip-insight-grid {{
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
        gap: 0.65rem;
    }}
    .rip-insight-box {{
        background-color: {COLORS["surface"]};
        border: 1px solid {COLORS["border"]};
        border-radius: 8px;
        padding: 0.6rem 0.75rem;
        font-size: 0.80rem;
        color: {COLORS["slate_mid"]};
        line-height: 1.42;
    }}
    .rip-insight-box.action {{
        background-color: #F8FBF9;
        border-color: #CBE0D2;
    }}
    .rip-insight-box-label {{
        font-size: 0.67rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: {COLORS["primary_dark"]};
        margin-bottom: 0.25rem;
    }}
    .rip-insight-foot {{
        margin-top: 0.48rem;
        font-size: 0.75rem;
        color: {COLORS["muted"]};
        line-height: 1.35;
    }}
</style>
"""


def _threshold_state_key(threshold_key: str) -> str:
    return f"p6_th_{threshold_key}"


def _init_insight_state() -> None:
    """Initialize strictly the 7 editable thresholds and local view filter state once."""
    for key, default_val in DEFAULT_INSIGHT_THRESHOLDS.items():
        s_key = _threshold_state_key(key)
        if s_key not in st.session_state:
            st.session_state[s_key] = float(default_val)
    if "p6_filter_categories" not in st.session_state:
        st.session_state["p6_filter_categories"] = list(insights.VALID_INSIGHT_CATEGORIES)
    if "p6_filter_statuses" not in st.session_state:
        st.session_state["p6_filter_statuses"] = list(insights.VALID_INSIGHT_STATUSES)
    if "p6_positive_only" not in st.session_state:
        st.session_state["p6_positive_only"] = False
    if "p6_keyword" not in st.session_state:
        st.session_state["p6_keyword"] = ""


def _reset_thresholds_to_defaults() -> None:
    """Reset all 7 editable insight thresholds back to config.DEFAULT_INSIGHT_THRESHOLDS."""
    for key, default_val in DEFAULT_INSIGHT_THRESHOLDS.items():
        st.session_state[_threshold_state_key(key)] = float(default_val)


def _format_metric_value(value: float | None, unit: str) -> str:
    if value is None:
        return "—"
    if unit == "%":
        return f"{value:.2f}%"
    if unit == "x":
        return f"{value:.2f}x"
    if unit == "days":
        return f"{value:,.1f} days"
    if unit == "count":
        return f"{int(round(value)):,}"
    return f"{value:,.2f}"


def _render_insight_card(item: insights.InsightItem) -> None:
    """Render a single evidence-bound card separating Observed Fact from Recommended Action."""
    border_color = _STATUS_BORDER_COLORS.get(item.status, "#94A3B8")
    bg, bdr, fg = _STATUS_BADGE_STYLES.get(item.status, ("#F1F5F9", "#CBD5E1", "#475569"))

    pills: list[str] = [
        f'<span class="rip-status-pill" style="background:{bg};border-color:{bdr};color:{fg};">{html.escape(item.status)}</span>'
    ]
    if item.is_positive and item.status == "Info":
        pills.append(
            f'<span class="rip-status-pill" '
            f'style="background:{COLORS["accent_pale"]};border-color:#BBF7D0;color:{COLORS["primary_dark"]};">'
            f'Positive</span>'
        )
    pills.append(f'<span class="rip-chip">{html.escape(item.category)}</span>')
    pills.append(f'<span class="rip-chip" style="font-family:monospace;">{html.escape(item.rule_id)}</span>')
    pills_html = "".join(pills)

    # Emit compact, zero-indentation HTML so CommonMark never opens a <pre><code> block
    card_html = (
        f'<div class="rip-insight-card" style="border-left: 4px solid {border_color};">'
        f'<div class="rip-insight-meta">{pills_html}</div>'
        f'<div class="rip-insight-title">{html.escape(item.title)}</div>'
        f'<div class="rip-insight-headline">{html.escape(item.headline)}</div>'
        f'<div class="rip-insight-grid">'
        f'<div class="rip-insight-box">'
        f'<div class="rip-insight-box-label">Observed Fact (Evidence)</div>'
        f'{html.escape(item.observed_fact)}'
        f'</div>'
        f'<div class="rip-insight-box action">'
        f'<div class="rip-insight-box-label">Recommended Action</div>'
        f'{html.escape(item.recommended_action)}'
        f'<div class="rip-insight-foot"><strong>Why:</strong> {html.escape(item.reason)}</div>'
        f'</div>'
        f'</div>'
        f'<div class="rip-insight-foot">'
        f'<strong>Suggested Owner:</strong> {html.escape(item.owner)} &nbsp;·&nbsp; '
        f'<strong>KPI to Track:</strong> {html.escape(item.kpi_to_track)}'
        f'</div>'
        f'</div>'
    )
    st.markdown(card_html, unsafe_allow_html=True)

    with st.expander(f"Evidence, Formula & Caveats — {item.rule_id}", expanded=False):
        obs_txt = _format_metric_value(item.observed_value, item.unit)
        th_txt = _format_metric_value(item.threshold_value, item.unit)
        if item.threshold_key:
            th_kind = f"Adjustable (`{item.threshold_key}`)"
        elif item.threshold_value is not None:
            th_kind = "Fixed constant (read-only)"
        else:
            th_kind = "Informational (no threshold trigger)"

        st.markdown(
            f"**Formula:** `{item.formula}`  \n"
            f"**Observed Value:** {obs_txt}  \n"
            f"**Threshold:** {th_txt} ({th_kind})"
        )
        if item.skip_reason:
            st.caption(f"**Skip reason:** {item.skip_reason}")
        if item.caveats:
            st.markdown("**Caveats & Scope Limitations:**")
            for cav in item.caveats:
                st.caption(f"- {cav}")


def _build_display_table(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    rename_map = {
        "rule_id": "Rule ID",
        "status": "Status",
        "positive_highlight": "Positive",
        "category": "Category",
        "title": "Title",
        "headline": "Headline",
        "observed_value": "Observed",
        "threshold_value": "Threshold",
        "unit": "Unit",
        "owner": "Owner",
        "kpi_to_track": "KPI to Track",
    }
    cols = [c for c in rename_map if c in df.columns]
    return df[cols].rename(columns=rename_map)


def render(filters: ActiveFilters, db_path: Path = DB_PATH) -> None:
    """Render Page 6 reusing cached M3/M4/M6 outputs and Phase 1/Phase 2 modules."""
    st.markdown(_PAGE6_SCOPED_CSS, unsafe_allow_html=True)
    _init_insight_state()

    db_path_str = str(Path(db_path).resolve())
    subtitle = format_scope_subtitle(filters)
    render_page_header("Business Insights & Recommendations", subtitle)

    options = cached_filter_options(filters.batch_id, db_path_str)

    with st.spinner("Evaluating rule-based business insights across active scope..."):
        bundle = cached_metrics_bundle(
            filters.batch_id,
            db_path_str,
            filters.start_date,
            filters.end_date,
            filters.countries,
            filters.include_non_product,
        )
        if bundle.kpis.total_orders == 0:
            render_empty_state(
                "No Transactions Match Active Filters",
                "Try widening the date range, selecting at least one country, or clicking Reset Global Filters.",
            )
            return

        rfm_res = cached_rfm_result(
            filters.batch_id,
            db_path_str,
            filters.start_date,
            filters.end_date,
            filters.countries,
            filters.include_non_product,
        )
        cohort_res = cached_cohort_result(
            filters.batch_id,
            db_path_str,
            filters.start_date,
            filters.end_date,
            filters.countries,
            filters.include_non_product,
            options.min_date,
            options.max_date,
        )

    # ---------------- Controls Panel: 7 Adjustable Thresholds + Local View Filters ----------------
    with st.expander("Customize Insight Thresholds & Local Filters", expanded=False):
        st.caption(
            "Only the 7 thresholds from DEFAULT_INSIGHT_THRESHOLDS below are user-adjustable. "
            "Adjustments re-evaluate all rules immediately without altering cached transaction data."
        )
        th_keys = list(DEFAULT_INSIGHT_THRESHOLDS.keys())
        col_left, col_right = st.columns(2, gap="medium")
        user_overrides: dict[str, float] = {}
        for idx, key in enumerate(th_keys):
            lo, hi = insights.ADJUSTABLE_THRESHOLD_BOUNDS[key]
            label = insights.ADJUSTABLE_THRESHOLD_LABELS[key]
            default_val = float(DEFAULT_INSIGHT_THRESHOLDS[key])
            target_col = col_left if idx % 2 == 0 else col_right
            with target_col:
                val = st.number_input(
                    label,
                    min_value=float(lo),
                    max_value=float(hi),
                    step=0.5,
                    format="%.1f",
                    key=_threshold_state_key(key),
                    help=f"Default: {default_val:.1f}% · Valid range: {lo:.1f}–{hi:.1f}%",
                )
                user_overrides[key] = float(val)

        btn_col, note_col = st.columns([1.0, 2.5])
        with btn_col:
            st.button(
                "Reset Thresholds to Defaults",
                on_click=_reset_thresholds_to_defaults,
                key="p6_reset_thresholds",
                width="stretch",
            )
        with note_col:
            st.caption(
                "Note: `cancellation_rate_warning_pct` compares against 'C'-prefixed "
                "**Cancelled Invoice Value Share (%)**, not invoice-count rate."
            )

        st.divider()
        st.caption(
            "Local filters below narrow only the insight cards, summary table, and filtered export — "
            "never the top KPI strip or synthesis charts."
        )
        fc1, fc2 = st.columns(2, gap="medium")
        with fc1:
            selected_categories = st.multiselect(
                "Filter by Category",
                options=list(insights.VALID_INSIGHT_CATEGORIES),
                key="p6_filter_categories",
            )
        with fc2:
            selected_statuses = st.multiselect(
                "Filter by Status",
                options=list(insights.VALID_INSIGHT_STATUSES),
                key="p6_filter_statuses",
            )
        fc3, fc4 = st.columns([2.2, 1.0], gap="medium")
        with fc3:
            keyword = st.text_input(
                "Search Rule ID, Title, Fact, Action, or Owner",
                placeholder="e.g., R14, retention, Netherlands, CRM",
                key="p6_keyword",
            )
        with fc4:
            st.markdown("<div style='height:1.55rem'></div>", unsafe_allow_html=True)
            positive_only = st.toggle(
                "Positive highlights only",
                key="p6_positive_only",
                help="Shows only Info rules marked with the Positive highlight indicator.",
            )

    # Evaluate all 16 rules via pure-Python Phase 1 engine
    report = insights.evaluate_business_insights(
        kpis=bundle.kpis,
        monthly_df=bundle.monthly,
        peak_month=bundle.peak_month,
        trough_month=bundle.trough_month,
        country_df=bundle.country,
        products_df=bundle.products,
        demand_heatmap=bundle.demand_heatmap,
        exclusion_audit=bundle.exclusion_audit,
        top_cancelled_skus=bundle.top_cancelled_skus,
        rfm_res=rfm_res,
        cohort_res=cohort_res,
        include_non_product=filters.include_non_product,
        thresholds=user_overrides,
    )

    # ---------------- Global Scope & Caveat Banners ----------------
    render_partial_month_notice(report.partial_months_present)
    if report.is_window_truncated:
        render_disclosure_banner(
            f"Window-scoped cohorts: start date ({filters.start_date}) is after dataset start ({options.min_date}). "
            "Retention and second-purchase insights reflect first observed purchase inside this window, "
            "not true full-dataset acquisition history.",
            tone="amber",
        )
    if filters.include_non_product:
        render_disclosure_banner(
            f"Non-product codes included: {format_int(report.non_product_rows_present)} non-product row(s) "
            "(e.g., POST, DOT, M, D, BANK CHARGES, AMAZONFEE) are active in this scope and affect "
            "revenue, customer, SKU, and cancellation metrics.",
            tone="amber",
        )

    st.markdown(
        f'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:0.75rem;align-items:stretch;margin-bottom:0.85rem;">'
        f'<div class="rip-banner info" style="margin-bottom:0;height:100%;">{html.escape(HISTORICAL_REVENUE_DISCLOSURE)}</div>'
        f'<div class="rip-banner info" style="margin-bottom:0;height:100%;">{html.escape(EXCLUSION_CANCELLATION_DISCLOSURE)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # ---------------- Top 4 KPI Summary Cards (Full Evaluated Rule Set) ----------------
    total_rules = len(report.items)
    warn_cnt = report.status_counts["Warning"]
    info_cnt = report.status_counts["Info"]
    healthy_cnt = report.status_counts["Healthy"]
    skipped_cnt = report.status_counts["Skipped"]
    evaluated_active = total_rules - skipped_cnt

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            "Rules Evaluated",
            format_int(total_rules),
            f"{format_int(evaluated_active)} evaluated · {len(report.thresholds_used)} editable thresholds",
            help_text="Full evaluated rule set (unaffected by local category/status/keyword filters).",
        )
    with k2:
        render_kpi_card(
            "Warning",
            format_int(warn_cnt),
            "Priority findings to review" if warn_cnt > 0 else "No active warnings",
            variant="warning" if warn_cnt > 0 else "default",
            help_text="Rules meeting or crossing their Warning threshold.",
        )
    with k3:
        pos_sub = (
            f"Incl. {format_int(report.positive_info_count)} Positive highlight(s)"
            if report.positive_info_count > 0
            else "Contextual & guardrail signals"
        )
        render_kpi_card(
            "Info",
            format_int(info_cnt),
            pos_sub,
            variant="default",
            help_text="Informational findings, guardrails, and positive factual highlights.",
        )
    with k4:
        render_kpi_card(
            "Healthy / Skipped",
            f"{format_int(healthy_cnt)} / {format_int(skipped_cnt)}",
            "Passing rules / insufficient scope",
            variant="default",
            help_text="Rules passing thresholds cleanly vs. skipped due to scope or sample-size guards.",
        )

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    # ---------------- Fixed Rule Constants (Read-Only Expander) ----------------
    with st.expander("Fixed Rule Constants & Minimum Sample Guards (Read-Only)", expanded=False):
        st.caption(
            "These 11 fixed triggers and sample-size guards cannot be edited in the UI. "
            "They are documented here and included in the Excel export."
        )
        fixed_df = report.fixed_constants_dataframe().rename(
            columns={"constant_name": "Constant", "value": "Value", "description": "Purpose"}
        )
        st.dataframe(
            fixed_df,
            width="stretch",
            hide_index=True,
            column_config={"Purpose": st.column_config.TextColumn(width="large")},
        )

    # ---------------- Accepted Phase 2 Synthesis Charts (Full Evaluated Set) ----------------
    full_df = report.to_dataframe()
    cmp_df = report.threshold_comparison_dataframe()

    c_left, c_right = st.columns(2, gap="medium")
    with c_left:
        st.plotly_chart(
            fig_insight_status_summary(full_df),
            width="stretch",
            config=PLOTLY_CONFIG,
        )
    with c_right:
        st.plotly_chart(
            fig_threshold_comparison(cmp_df),
            width="stretch",
            config=PLOTLY_CONFIG,
        )
    st.caption(
        "Synthesis charts reflect the complete 16-rule evaluation for the active global scope "
        "and current threshold settings (unaffected by local card/table filters)."
    )

    st.divider()

    # ---------------- Prioritized Insight Cards (Local Filters Applied) ----------------
    filtered_items = report.filter_items(
        statuses=selected_statuses,
        categories=selected_categories,
        positive_only=bool(positive_only),
        keyword=keyword,
    )
    filtered_df = report.to_dataframe(filtered_items)

    render_section_header(
        "Prioritized Insights & Recommendations",
        "Ordered by status (Warning → Info → Healthy → Skipped) and Rule ID. "
        "Observed facts are strictly separated from recommendations.",
    )
    render_filter_count_badge(
        f"Showing {format_int(len(filtered_items))} of {format_int(total_rules)} rules matching local filters"
    )

    if not filtered_items:
        render_empty_state(
            "No Insights Match Local Filters",
            "Select at least one category and status, turn off 'Positive highlights only', or clear search.",
        )
    else:
        for item in filtered_items:
            _render_insight_card(item)

    # ---------------- Structured Summary Table ----------------
    st.divider()
    render_section_header(
        "Insights Summary Table",
        "Compact view of all rules matching your current local filters.",
    )
    if filtered_df.empty:
        st.info("No rows to display for the current local filters.")
    else:
        st.dataframe(
            _build_display_table(filtered_df),
            width="stretch",
            hide_index=True,
            column_config={
                "Title": st.column_config.TextColumn(width="medium"),
                "Headline": st.column_config.TextColumn(width="large"),
                "Observed": st.column_config.NumberColumn(format="%.2f"),
                "Threshold": st.column_config.NumberColumn(format="%.1f"),
                "Positive": st.column_config.CheckboxColumn(),
            },
        )

    # ---------------- CSV & Excel Exports (M5 Exact Safety Rules) ----------------
    st.divider()
    render_section_header(
        "Export Business Insights Report",
        "Filtered CSV and multi-sheet Excel report including thresholds, fixed constants, and disclosures.",
    )
    metadata: dict[str, Any] = {
        "Report": "Business Insights & Recommendations",
        "Global Scope": subtitle,
        "Status Counts": (
            f"Warning: {warn_cnt}, Info: {info_cnt} (incl. {report.positive_info_count} Positive), "
            f"Healthy: {healthy_cnt}, Skipped: {skipped_cnt}"
        ),
        "Rules Shown (Local Filters)": f"{len(filtered_items)} of {total_rules}",
        "Partial Months": ", ".join(report.partial_months_present) or "None",
        "Window Truncated?": str(report.is_window_truncated),
        "Non-Product Codes Included?": str(filters.include_non_product),
        "Historical Revenue Disclosure": HISTORICAL_REVENUE_DISCLOSURE,
        "Cancellation Disclosure": EXCLUSION_CANCELLATION_DISCLOSURE,
    }
    render_export_toolbar(
        csv_df=filtered_df,
        csv_filename="business_insights_filtered.csv",
        excel_sheets={
            "Insights (Filtered)": filtered_df,
            "All Rules (Full Scope)": full_df,
            "Thresholds Used": report.thresholds_used_dataframe(),
            "Fixed Rule Constants": report.fixed_constants_dataframe(),
        },
        excel_filename="business_insights_report.xlsx",
        metadata=metadata,
        key_prefix="p6_export",
    )
