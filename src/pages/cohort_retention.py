"""Page 4: Customer Retention & Cohort Analysis."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from config import DB_PATH, HISTORICAL_REVENUE_DISCLOSURE
from src.ui.charts import (
    fig_cohort_decay_curves,
    fig_cohort_heatmap,
    fig_cohort_repeat_stacked,
    fig_time_to_second_purchase,
)
from src.ui.components import (
    PLOTLY_CONFIG,
    format_scope_subtitle,
    render_disclosure_banner,
    render_empty_state,
    render_export_toolbar,
    render_kpi_card,
    render_page_header,
    render_section_header,
)
from src.ui.state import ActiveFilters, cached_cohort_result, cached_filter_options
from src.utils.formatting import format_currency, format_days, format_int, format_pct

_REASON_LABELS = {
    "dataset_start": "dataset begins mid-month",
    "dataset_end": "dataset ends mid-month",
    "window_start": "selected start date mid-month",
    "window_end": "selected end date mid-month",
    "dataset_flag": "flagged partial in dataset",
}


def render(filters: ActiveFilters, db_path: Path = DB_PATH) -> None:
    """Render Cohort Retention & Repeat Dynamics using full-dataset bounds for completeness."""
    db_path_str = str(Path(db_path).resolve())
    subtitle = format_scope_subtitle(filters)
    render_page_header("Customer Retention & Cohort Analysis", subtitle)

    # Full active dataset boundaries come strictly from dataset metadata (never filtered tx_df)
    options = cached_filter_options(filters.batch_id, db_path_str)

    with st.spinner("Computing acquisition cohorts and retention matrices..."):
        res = cached_cohort_result(
            filters.batch_id,
            db_path_str,
            filters.start_date,
            filters.end_date,
            filters.countries,
            filters.include_non_product,
            options.min_date,
            options.max_date,
        )

    kpis = res.summary_kpis
    if kpis["total_cohorts"] == 0:
        render_empty_state(
            "No Identified Customers in Active Scope",
            "Guest transactions are excluded from cohort retention analysis. "
            "Adjust the global date range or market filters to view cohorts.",
        )
        return

    # ---------------- Scope, Partial-Month & Non-CLV Disclosure Banners ----------------
    b1, b2 = st.columns(2, gap="small")
    with b1:
        render_disclosure_banner(
            f"Customer-level scope: excludes {format_int(res.excluded_guest_rows)} guest rows "
            f"({format_currency(res.excluded_guest_revenue)}) missing CustomerID.",
            tone="info",
        )
    with b2:
        render_disclosure_banner(
            "Average Observed Revenue per Active Customer measures historical observed revenue "
            f"in each cell divided by active customers in that cell. {HISTORICAL_REVENUE_DISCLOSURE}",
            tone="info",
        )

    if res.is_window_truncated:
        render_disclosure_banner(
            f"Window-scoped cohorts: start date ({filters.start_date}) is after the dataset start "
            f"({options.min_date}). Each customer's cohort reflects their first observed purchase "
            "within the selected window, not their true historical first purchase across the full dataset.",
            tone="amber",
        )

    if res.partial_months:
        parts = []
        for m in sorted(res.partial_months):
            reason_txt = ", ".join(_REASON_LABELS.get(r, r) for r in res.partial_month_reasons.get(m, ()))
            parts.append(f"{m} ({reason_txt})")
        render_disclosure_banner(
            "Incomplete month(s) detected: "
            + "; ".join(parts)
            + ". Marked with '*' on the heatmap and excluded from complete-month weighted KPIs, "
            "average complete cohort size, and best M1 cohort selection.",
            tone="amber",
        )

    # ---------------- Top 5 Complete-Month KPI Cards ----------------
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        if kpis["m1_weighted_retention_pct"] is not None:
            m1_val = format_pct(kpis["m1_weighted_retention_pct"])
            m1_sub = (
                f"{format_int(kpis['m1_eligible_active'])} / {format_int(kpis['m1_eligible_cohort_size_sum'])} "
                f"({kpis['m1_eligible_cohort_count']} eligible cohorts)"
            )
        else:
            m1_val = "—"
            m1_sub = "0 eligible complete cohorts"
        render_kpi_card(
            "Month-1 Retention (Weighted)",
            m1_val,
            m1_sub,
            help_text=(
                "R(1) = 100 × sum(active at M1) / sum(original cohort size) strictly across "
                "cohorts with complete acquisition and M1 target months."
            ),
        )
    with k2:
        if kpis["m3_weighted_retention_pct"] is not None:
            m3_val = format_pct(kpis["m3_weighted_retention_pct"])
            m3_sub = (
                f"{format_int(kpis['m3_eligible_active'])} / {format_int(kpis['m3_eligible_cohort_size_sum'])} "
                f"({kpis['m3_eligible_cohort_count']} eligible cohorts)"
            )
        else:
            m3_val = "—"
            m3_sub = "0 eligible complete cohorts"
        render_kpi_card(
            "Month-3 Retention (Weighted)",
            m3_val,
            m3_sub,
            help_text=(
                "R(3) = 100 × sum(active at M3) / sum(original cohort size) strictly across "
                "cohorts with complete acquisition and M3 target months."
            ),
        )
    with k3:
        avg_size = (
            format_int(kpis["avg_complete_cohort_size"])
            if kpis["avg_complete_cohort_size"] is not None
            else "—"
        )
        render_kpi_card(
            "Avg Complete Cohort Size",
            avg_size,
            f"{kpis['complete_cohorts']} complete of {kpis['total_cohorts']} cohorts",
            help_text="Mean initial size across complete acquisition months only.",
        )
    with k4:
        med_2nd = (
            format_days(kpis["median_days_to_second"], decimals=0)
            if kpis["median_days_to_second"] is not None
            else "—"
        )
        render_kpi_card(
            "Median Days to 2nd Order",
            med_2nd,
            f"{format_int(kpis['same_day_repeat_count'])} same-day · {format_int(kpis['repeat_customers_count'])} repeat",
            help_text=(
                "Calendar-day gap between each repeat customer's 1st and 2nd distinct order "
                "(earliest InvoiceDate per invoice_no). Excludes one-time buyers."
            ),
        )
    with k5:
        if kpis["best_m1_complete_cohort"] is not None:
            best_val = kpis["best_m1_complete_cohort"]
            best_sub = (
                f"{format_pct(kpis['best_m1_complete_retention_pct'])} "
                f"(n={format_int(kpis['best_m1_complete_cohort_size'])})"
            )
        else:
            best_val = "—"
            best_sub = "0 eligible M1 cohorts"
        render_kpi_card(
            "Best Complete M1 Cohort",
            best_val,
            best_sub,
            help_text="Highest M1 retention strictly among cohorts eligible at index 1.",
        )

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    # ---------------- Cohort Heatmap (With Display-Only Metric & Row Controls) ----------------
    all_cohort_months = list(res.cohort_sizes.index)
    hm_metric = st.radio(
        "Heatmap Metric",
        options=["retention_pct", "active_customers", "avg_observed_revenue_per_active"],
        format_func=lambda m: {
            "retention_pct": "Retention %",
            "active_customers": "Active Customers",
            "avg_observed_revenue_per_active": "Average Observed Revenue per Active Customer",
        }[m],
        horizontal=True,
        key="p4_hm_metric",
    )
    visible_cohorts = st.multiselect(
        "Display Cohorts (Heatmap only)",
        options=all_cohort_months,
        default=all_cohort_months,
        key="p4_visible_cohorts",
        help="Display filter only; KPI cards and weighted retention curve always use full eligible global scope.",
    )

    st.plotly_chart(
        fig_cohort_heatmap(res, metric=hm_metric, visible_cohorts=visible_cohorts),
        width="stretch",
        config=PLOTLY_CONFIG,
    )
    st.caption(
        "Cells marked with '*' belong to an incomplete acquisition or target month and are excluded "
        "from complete-month weighted averages. Blank cells indicate future out-of-window months."
    )

    # ---------------- Decay Curves & Repeat-by-Cohort ----------------
    complete_defaults = [m for m in all_cohort_months if m not in res.partial_months][:4]
    col_curve, col_rep = st.columns(2, gap="medium")
    with col_curve:
        curve_cohorts = st.multiselect(
            "Highlight Cohort Curves",
            options=all_cohort_months,
            default=complete_defaults,
            key="p4_curve_cohorts",
        )
        st.plotly_chart(
            fig_cohort_decay_curves(res, selected_cohorts=curve_cohorts),
            width="stretch",
            config=PLOTLY_CONFIG,
        )
    with col_rep:
        st.markdown("<div style='height:4.3rem'></div>", unsafe_allow_html=True)
        st.plotly_chart(
            fig_cohort_repeat_stacked(res.cohort_repeat_breakdown),
            width="stretch",
            config=PLOTLY_CONFIG,
        )

    # ---------------- Time to Second Purchase ----------------
    st.plotly_chart(
        fig_time_to_second_purchase(
            res.time_to_second_purchase_days,
            median_days=kpis["median_days_to_second"],
        ),
        width="stretch",
        config=PLOTLY_CONFIG,
    )
    if kpis["repeat_customers_count"] > 0:
        st.caption(
            f"Based on {format_int(kpis['repeat_customers_count'])} repeat customers with 2+ distinct orders "
            f"({format_int(kpis['excluded_one_time_count'])} one-time customers excluded). "
            f"Mean: {format_days(kpis['mean_days_to_second'])}, "
            f"Median: {format_days(kpis['median_days_to_second'], decimals=0)}, "
            f"75th pct: {format_days(kpis['p75_days_to_second'], decimals=0)}, "
            f"Same-day repeat orders (0 d): {format_int(kpis['same_day_repeat_count'])}."
        )

    # ---------------- Weighted Curve Audit Table ----------------
    with st.expander("Weighted Retention Denominator Breakdown (By Month Index)"):
        wc_display = res.weighted_retention_curve.rename(
            columns={
                "cohort_index": "Index (M#)",
                "eligible_cohort_count": "Eligible Cohorts",
                "eligible_active_customers": "Active Sum",
                "eligible_cohort_size_sum": "Cohort Size Sum",
                "weighted_retention_pct": "Weighted Retention %",
            }
        )
        st.dataframe(
            wc_display,
            width="stretch",
            hide_index=True,
            column_config={"Weighted Retention %": st.column_config.NumberColumn(format="%.2f%%")},
        )

    # ---------------- Exports (M5 exact 50K data-row guard & formula-safe CSV) ----------------
    st.divider()
    render_section_header(
        "Export Cohort Retention Data",
        "All sheets reflect the active global filter scope.",
    )
    ret_export = res.retention_pct_matrix.reset_index()
    ret_export.columns = ["cohort_month"] + [f"M{int(c)}" for c in res.retention_pct_matrix.columns]

    act_export = res.active_customers_matrix.reset_index()
    act_export.columns = ["cohort_month"] + [f"M{int(c)}" for c in res.active_customers_matrix.columns]

    arpr_export = res.avg_observed_rev_matrix.reset_index()
    arpr_export.columns = ["cohort_month"] + [f"M{int(c)}" for c in res.avg_observed_rev_matrix.columns]

    render_export_toolbar(
        csv_df=res.long_table,
        csv_filename="cohort_retention_long.csv",
        excel_sheets={
            "Cohort Retention %": ret_export,
            "Active Customers": act_export,
            "Avg Obs Rev per Active": arpr_export,
            "Weighted Curve": res.weighted_retention_curve,
            "Cohort Repeat Split": res.cohort_repeat_breakdown,
        },
        excel_filename="cohort_retention_report.xlsx",
        metadata={
            "Report": "Customer Retention & Cohort Analysis",
            "Global Scope": subtitle,
            "Dataset Full Bounds": f"{options.min_date} to {options.max_date}",
            "Window Truncated?": str(res.is_window_truncated),
            "Partial Months": ", ".join(sorted(res.partial_months)) or "None",
            "Revenue Metric Note": "Average Observed Revenue per Active Customer (not CLV or predictive LTV).",
            "M1 Eligible Denominator": f"{kpis['m1_eligible_active']} / {kpis['m1_eligible_cohort_size_sum']} across {kpis['m1_eligible_cohort_count']} cohorts",
            "M3 Eligible Denominator": f"{kpis['m3_eligible_active']} / {kpis['m3_eligible_cohort_size_sum']} across {kpis['m3_eligible_cohort_count']} cohorts",
        },
        currency_cols=("cohort_revenue", "avg_observed_revenue_per_active"),
        pct_cols=("retention_pct", "weighted_retention_pct", "repeat_rate_pct", "one_time_rate_pct"),
        int_cols=(
            "cohort_size",
            "active_customers",
            "eligible_cohort_count",
            "eligible_active_customers",
            "eligible_cohort_size_sum",
            "repeat_customers",
            "one_time_customers",
        ),
        key_prefix="p4_export",
    )
