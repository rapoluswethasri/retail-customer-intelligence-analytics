"""Page 1: Executive Overview — store-level KPIs, trends, geography, demand, and audit."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from config import DB_PATH, EXCLUSION_CANCELLATION_DISCLOSURE, EXCLUSION_REASON_LABELS
from src.ui.charts import (
    fig_demand_heatmap,
    fig_mom_growth,
    fig_monthly_combo,
    fig_top_countries,
    fig_uk_donut,
)
from src.ui.components import (
    PLOTLY_CONFIG,
    format_scope_subtitle,
    render_disclosure_banner,
    render_empty_state,
    render_export_toolbar,
    render_kpi_row,
    render_page_header,
    render_partial_month_notice,
    render_section_header,
)
from src.ui.state import (
    ActiveFilters,
    cached_exclusion_summary,
    cached_metrics_bundle,
)
from src.utils.formatting import format_currency, format_int, format_pct


def render(filters: ActiveFilters, db_path: Path = DB_PATH) -> None:
    """Render Executive Overview using live M3/M4 calculations for the active filter scope."""
    db_path_str = str(Path(db_path).resolve())
    subtitle = format_scope_subtitle(filters)
    render_page_header("Executive Overview", subtitle)

    with st.spinner("Loading executive performance metrics..."):
        bundle = cached_metrics_bundle(
            filters.batch_id,
            db_path_str,
            filters.start_date,
            filters.end_date,
            filters.countries,
            filters.include_non_product,
        )
        excl_summary_df = cached_exclusion_summary(filters.batch_id, db_path_str)

    kpis = bundle.kpis
    audit = bundle.exclusion_audit

    if kpis.total_orders == 0:
        render_empty_state(
            "No Transactions Match Active Filters",
            "Try widening the date range, selecting at least one country, or clicking Reset Global Filters.",
        )
        return

    render_partial_month_notice(kpis.partial_months_present)

    # Row 1: Primary KPI Strip (equal-height responsive grid)
    render_kpi_row(
        [
            {
                "label": "Total Revenue",
                "value": format_currency(kpis.total_revenue, compact=True),
                "sublabel": f"Exact: {format_currency(kpis.total_revenue)}",
                "help_text": "Sum of valid completed sales line revenue (includes guest orders).",
            },
            {
                "label": "Total Orders",
                "value": format_int(kpis.total_orders),
                "sublabel": f"Incl. {format_int(kpis.guest_order_count)} guest orders",
                "help_text": "Distinct non-cancelled invoice numbers in active filter scope.",
            },
            {
                "label": "Identified Customers",
                "value": format_int(kpis.identified_customers),
                "sublabel": "Excludes guest checkouts",
                "help_text": "Distinct non-null CustomerID values with valid purchases.",
            },
            {
                "label": "Units Sold",
                "value": format_int(kpis.units_sold, compact=True),
                "sublabel": f"Exact: {format_int(kpis.units_sold)}",
                "help_text": "Total valid unit quantities sold.",
            },
            {
                "label": "Mean Order Value",
                "value": format_currency(kpis.mean_order_value),
                "sublabel": f"Median {format_currency(kpis.median_order_value)} · IQR {format_currency(kpis.order_value_iqr)}",
                "help_text": "Mean invoice value alongside median & IQR to highlight wholesale order skew.",
            },
        ]
    )

    # Row 2: Secondary Context Strip (scoped identically to active filters)
    cancel_share_str = (
        format_pct(kpis.cancelled_value_share_pct)
        if kpis.cancelled_value_share_pct is not None
        else "—"
    )
    render_kpi_row(
        [
            {
                "label": "Cancelled Invoice Value Share (%)",
                "value": cancel_share_str,
                "sublabel": f"{format_int(kpis.cancelled_invoice_count)} 'C' invoices · {format_currency(audit['cancelled_value'])}",
                "variant": "danger" if (kpis.cancelled_value_share_pct or 0.0) >= 5.0 else "compact",
                "help_text": (
                    "100 × cancelled_value / (total_revenue + cancelled_value) using 'C'-prefixed "
                    "cancelled invoices only, scoped identically to active filters."
                ),
            },
            {
                "label": "Guest Revenue Share (%)",
                "value": format_pct(kpis.guest_revenue_pct),
                "sublabel": f"{format_currency(kpis.guest_revenue)} across {format_int(kpis.guest_order_count)} orders",
                "variant": "compact",
                "help_text": "Valid sales without CustomerID; included here, excluded from RFM & cohorts.",
            },
            {
                "label": "Non-'C' Negative Qty Adjustments",
                "value": format_int(audit["negative_adj_row_count"]),
                "sublabel": f"{format_int(audit['negative_adj_units'])} abs. units · {format_currency(audit['negative_adj_value'])}",
                "variant": "compact",
                "help_text": "Non-'C' negative-quantity records quarantined separately from cancelled invoices.",
            },
        ],
        compact_row=True,
    )

    st.markdown("<div style='height:0.25rem'></div>", unsafe_allow_html=True)

    # Visual Row 1: Monthly Trend & UK vs. International
    left1, right1 = st.columns([1.65, 1.0], gap="medium")
    with left1:
        ctrl_a, ctrl_b = st.columns([2, 1])
        with ctrl_a:
            trend_metric = st.radio(
                "Trend Metric",
                options=["revenue", "orders", "units_sold"],
                format_func=lambda m: {"revenue": "Revenue (£)", "orders": "Orders", "units_sold": "Units Sold"}[m],
                horizontal=True,
                key="p1_trend_metric",
            )
        with ctrl_b:
            show_roll = st.checkbox(
                "Show 3M Avg",
                value=True,
                disabled=(trend_metric != "revenue"),
                key="p1_show_roll",
            )
        st.plotly_chart(
            fig_monthly_combo(bundle.monthly, metric=trend_metric, show_rolling_avg=show_roll),
            width="stretch",
            config=PLOTLY_CONFIG,
        )

    with right1:
        st.plotly_chart(fig_uk_donut(bundle.uk_split), width="stretch", config=PLOTLY_CONFIG)
        if bundle.peak_month is not None and bundle.trough_month is not None:
            st.markdown(
                f"""
                <div style="margin-top:0.2rem;">
                    <span class="rip-chip emerald">Peak Complete: {bundle.peak_month['invoice_month']} ({format_currency(bundle.peak_month['revenue'], compact=True)})</span>
                    <span class="rip-chip amber">Trough Complete: {bundle.trough_month['invoice_month']} ({format_currency(bundle.trough_month['revenue'], compact=True)})</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Visual Row 2: MoM Growth & Top Countries
    left2, right2 = st.columns(2, gap="medium")
    with left2:
        st.plotly_chart(fig_mom_growth(bundle.monthly), width="stretch", config=PLOTLY_CONFIG)
        st.caption("MoM growth compares consecutive complete calendar months only; gap and partial months show no bar.")
    with right2:
        ex_uk = st.toggle("Exclude United Kingdom (focus on international)", value=False, key="p1_ex_uk")
        st.plotly_chart(
            fig_top_countries(bundle.country, top_n=10, exclude_uk=ex_uk),
            width="stretch",
            config=PLOTLY_CONFIG,
        )

    # Visual Row 3: Demand Heatmap
    st.plotly_chart(fig_demand_heatmap(bundle.demand_heatmap), width="stretch", config=PLOTLY_CONFIG)
    st.caption(
        "Each cell counts distinct invoices within that weekday/hour slot. "
        "An invoice spanning multiple time slots is counted once in each slot it touches."
    )

    # Data Quality & Reconciliation Audit Expander
    with st.expander("Data Quality & Audit Reconciliation (Full Active Batch)"):
        render_disclosure_banner(EXCLUSION_CANCELLATION_DISCLOSURE, tone="info")
        if not excl_summary_df.empty:
            audit_display = excl_summary_df.copy()
            audit_display["category_label"] = audit_display["exclusion_reason"].map(EXCLUSION_REASON_LABELS)
            st.dataframe(
                audit_display[["category_label", "row_count", "distinct_invoices", "abs_units", "abs_value"]].rename(
                    columns={
                        "category_label": "Audit Category",
                        "row_count": "Rows",
                        "distinct_invoices": "Invoices",
                        "abs_units": "Abs. Units",
                        "abs_value": "Abs. Value (£)",
                    }
                ),
                width="stretch",
                hide_index=True,
                column_config={
                    "Audit Category": st.column_config.TextColumn(width="large"),
                    "Abs. Value (£)": st.column_config.NumberColumn(format="£%,.2f"),
                },
            )
        else:
            st.info("No excluded audit rows exist in the active batch.")

    # Export Toolbar
    st.divider()
    render_section_header("Export Executive Summary", "Downloads reflect the currently active global filters.")
    kpi_export_df = pd.DataFrame(
        [
            {"Metric": "Total Revenue (£)", "Value": kpis.total_revenue},
            {"Metric": "Total Orders", "Value": kpis.total_orders},
            {"Metric": "Identified Customers", "Value": kpis.identified_customers},
            {"Metric": "Units Sold", "Value": kpis.units_sold},
            {"Metric": "Mean Order Value (£)", "Value": kpis.mean_order_value},
            {"Metric": "Median Order Value (£)", "Value": kpis.median_order_value},
            {"Metric": "Order Value IQR (£)", "Value": kpis.order_value_iqr},
            {"Metric": "Guest Revenue (£)", "Value": kpis.guest_revenue},
            {"Metric": "Guest Revenue Share (%)", "Value": kpis.guest_revenue_pct},
            {"Metric": "Cancelled Invoice Value (£, 'C' prefix)", "Value": audit["cancelled_value"]},
            {"Metric": "Distinct Cancelled Invoices ('C' prefix)", "Value": kpis.cancelled_invoice_count},
            {"Metric": "Cancelled Invoice Value Share (%)", "Value": kpis.cancelled_value_share_pct},
        ]
    )
    render_export_toolbar(
        csv_df=bundle.monthly,
        csv_filename="executive_monthly_trends.csv",
        excel_sheets={
            "KPIs": kpi_export_df,
            "Monthly Trends": bundle.monthly,
            "Countries": bundle.country,
            "Exclusions Audit": excl_summary_df,
        },
        excel_filename="executive_overview_report.xlsx",
        metadata={
            "Report": "Executive Overview",
            "Scope": subtitle,
            "Partial Months": ", ".join(kpis.partial_months_present) or "None",
            "Cancellation Disclosure": EXCLUSION_CANCELLATION_DISCLOSURE,
        },
        currency_cols=("revenue", "avg_order_value", "prev_complete_month_revenue", "rolling_3m_avg_revenue", "abs_value"),
        pct_cols=("guest_revenue_pct", "mom_growth_pct", "revenue_share_pct", "cumulative_share_pct"),
        int_cols=("orders", "identified_customers", "units_sold", "row_count", "distinct_invoices", "abs_units"),
        key_prefix="p1_export",
    )
