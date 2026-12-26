"""Page 3: Product Performance — SKU rankings, Pareto ABC, price/volume, and cancellations."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from config import DB_PATH, EXCLUSION_CANCELLATION_DISCLOSURE
from src.analytics.metrics import get_top_and_bottom_products
from src.ui.charts import (
    fig_pareto_curve,
    fig_price_qty_scatter,
    fig_top_bottom_products,
    fig_top_cancelled_skus,
)
from src.ui.components import (
    PLOTLY_CONFIG,
    format_scope_subtitle,
    render_disclosure_banner,
    render_empty_state,
    render_export_toolbar,
    render_filter_count_badge,
    render_kpi_row,
    render_page_header,
    render_section_header,
)
from src.ui.state import ActiveFilters, cached_metrics_bundle
from src.utils.formatting import format_currency, format_int, format_pct


def render(filters: ActiveFilters, db_path: Path = DB_PATH) -> None:
    """Render Product Performance with full-population Pareto ABC and display-only min_orders."""
    db_path_str = str(Path(db_path).resolve())
    subtitle = format_scope_subtitle(filters)
    render_page_header("Product Performance", subtitle)

    with st.spinner("Computing product metrics and Pareto ABC classification..."):
        bundle = cached_metrics_bundle(
            filters.batch_id,
            db_path_str,
            filters.start_date,
            filters.end_date,
            filters.countries,
            filters.include_non_product,
        )

    prod_full = bundle.products
    audit = bundle.exclusion_audit
    cancelled_skus = bundle.top_cancelled_skus

    if prod_full.empty:
        render_empty_state(
            "No Products Match Active Filters",
            "Try adjusting the global date range, market selection, or clicking Reset Global Filters.",
        )
        return

    # ---------------- Full Globally Filtered Population KPIs ----------------
    total_skus = int(len(prod_full))
    total_rev = float(prod_full["revenue"].sum())
    total_units = int(prod_full["units_sold"].sum())
    avg_realized_price = (total_rev / total_units) if total_units > 0 else 0.0

    # Explicit Top 10 Products Revenue Share formula over full eligible population
    top10_rev = float(prod_full.sort_values("revenue", ascending=False).head(10)["revenue"].sum())
    top10_share_pct = (100.0 * top10_rev / total_rev) if total_rev > 0 else 0.0

    class_a_count = int((prod_full["abc_class"] == "A").sum())
    class_a_pct = (100.0 * class_a_count / total_skus) if total_skus > 0 else 0.0
    cancelled_sku_count = int(len(cancelled_skus))

    render_kpi_row(
        [
            {
                "label": "Active SKUs Sold",
                "value": format_int(total_skus),
                "sublabel": "Full eligible population",
                "help_text": "Distinct StockCodes with valid completed sales in global filter scope.",
            },
            {
                "label": "Avg Realized Unit Price",
                "value": format_currency(avg_realized_price),
                "sublabel": "Quantity-weighted",
                "help_text": "Total valid product revenue divided by total units sold.",
            },
            {
                "label": "Top 10 Products Share",
                "value": format_pct(top10_share_pct),
                "sublabel": f"{format_currency(top10_rev, compact=True)} of {format_currency(total_rev, compact=True)}",
                "help_text": (
                    "100 × (sum of revenue for top 10 SKUs / total eligible product revenue). "
                    "Local ABC, keyword, and min-orders filters never alter this denominator."
                ),
            },
            {
                "label": "Class A SKUs (80% Rev)",
                "value": format_int(class_a_count),
                "sublabel": f"{format_pct(class_a_pct)} of active SKUs",
                "help_text": "Pareto Class A SKUs computed over the full globally filtered population.",
            },
            {
                "label": "Top Cancelled SKUs Shown",
                "value": format_int(cancelled_sku_count),
                "sublabel": f"{format_int(audit['cancelled_invoice_count'])} 'C' invoices in scope",
                "variant": "compact",
                "help_text": "Count of top 'C'-prefixed cancelled-invoice SKUs available in chart below (max 10).",
            },
        ]
    )

    st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)

    # ---------------- Display Controls for Top / Bottom N ----------------
    c_sort, c_n, c_min = st.columns([1.4, 0.9, 1.3])
    with c_sort:
        rank_metric = st.radio(
            "Rank Top / Bottom By",
            options=["revenue", "units_sold", "orders"],
            format_func=lambda m: {"revenue": "Revenue (£)", "units_sold": "Units Sold", "orders": "Orders"}[m],
            horizontal=True,
            key="p3_rank_metric",
        )
    with c_n:
        top_n = st.slider("Top / Bottom N", min_value=5, max_value=25, value=10, step=1, key="p3_top_n")
    with c_min:
        min_orders = st.slider(
            "Display Min Orders (Top/Bottom only)",
            min_value=1,
            max_value=25,
            value=1,
            step=1,
            key="p3_min_orders",
            help="Filters Top/Bottom lists only. Pareto ABC classes and revenue shares remain full-population.",
        )

    top_df, bottom_df = get_top_and_bottom_products(
        prod_full,
        n=top_n,
        sort_by=rank_metric,
        min_orders=min_orders,
    )

    col_top, col_bot = st.columns(2, gap="medium")
    with col_top:
        st.plotly_chart(
            fig_top_bottom_products(top_df, title=f"Top {top_n} Products", metric=rank_metric),
            width="stretch",
            config=PLOTLY_CONFIG,
        )
    with col_bot:
        st.plotly_chart(
            fig_top_bottom_products(
                bottom_df,
                title=f"Bottom {top_n} Products (Min {min_orders} Order{'s' if min_orders > 1 else ''})",
                metric=rank_metric,
                bar_color="#94A3B8",
            ),
            width="stretch",
            config=PLOTLY_CONFIG,
        )

    # ---------------- Pareto Curve & Price vs Quantity Scatter ----------------
    p_left, p_right = st.columns([1.2, 1.0], gap="medium")
    with p_left:
        st.plotly_chart(fig_pareto_curve(prod_full), width="stretch", config=PLOTLY_CONFIG)
        abc_counts = prod_full["abc_class"].value_counts().to_dict()
        st.markdown(
            f"""
            <div>
                <span class="rip-chip emerald">Class A: {format_int(abc_counts.get('A', 0))} SKUs</span>
                <span class="rip-chip">Class B: {format_int(abc_counts.get('B', 0))} SKUs</span>
                <span class="rip-chip amber">Class C: {format_int(abc_counts.get('C', 0))} SKUs</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with p_right:
        use_log = st.toggle("Use Log Scales", value=True, key="p3_log_scale")
        st.plotly_chart(fig_price_qty_scatter(prod_full, log_scale=use_log), width="stretch", config=PLOTLY_CONFIG)

    # ---------------- Cancelled-Invoice SKUs ('C' Prefix Only) ----------------
    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    render_disclosure_banner(
        f"{EXCLUSION_CANCELLATION_DISCLOSURE} "
        f"(Non-'C' negative-quantity adjustments in active scope: {format_int(audit['negative_adj_row_count'])} rows, "
        f"{format_currency(audit['negative_adj_value'])}.)",
        tone="info",
    )
    st.plotly_chart(fig_top_cancelled_skus(cancelled_skus), width="stretch", config=PLOTLY_CONFIG)

    st.divider()

    # ---------------- Searchable Product Directory (Local Filters) ----------------
    render_section_header(
        "Product Directory (Local Search & ABC Filter)",
        "Keyword and ABC filters narrow the table and CSV export below without altering KPI cards or full-population shares.",
    )
    f1, f2 = st.columns([2, 1])
    with f1:
        kw = st.text_input(
            "Search StockCode or Description",
            value="",
            placeholder="e.g., 85123A or HEART",
            key="p3_keyword",
        ).strip()
    with f2:
        abc_sel = st.multiselect(
            "ABC Class",
            options=["A", "B", "C"],
            default=["A", "B", "C"],
            key="p3_abc_filter",
        )

    table_df = prod_full.loc[prod_full["abc_class"].isin(abc_sel)].copy()
    if kw:
        mask = table_df["stock_code"].astype(str).str.contains(kw, case=False, na=False) | table_df[
            "description"
        ].astype(str).str.contains(kw, case=False, na=False)
        table_df = table_df.loc[mask]

    render_filter_count_badge(
        f"Showing {format_int(len(table_df))} of {format_int(total_skus)} SKUs matching local filters"
    )

    if table_df.empty:
        render_empty_state(
            "No Products Match Local Filters",
            "Try clearing the keyword search or selecting at least one ABC class.",
        )
    else:
        rename_map = {
            "stock_code": "SKU",
            "description": "Description",
            "abc_class": "ABC",
            "revenue": "Revenue (£)",
            "revenue_share_pct": "Share %",
            "cumulative_revenue_pct": "Cum. %",
            "units_sold": "Units",
            "orders": "Orders",
            "identified_customers": "Custs",
            "avg_realized_price": "Avg £",
        }
        st.dataframe(
            table_df[list(rename_map.keys())].rename(columns=rename_map),
            width="stretch",
            hide_index=True,
            column_config={
                "SKU": st.column_config.TextColumn(),
                "Description": st.column_config.TextColumn(width="large"),
                "ABC": st.column_config.TextColumn(),
                "Revenue (£)": st.column_config.NumberColumn(format="£%,.2f"),
                "Share %": st.column_config.NumberColumn(format="%.2f%%"),
                "Cum. %": st.column_config.NumberColumn(format="%.1f%%"),
                "Units": st.column_config.NumberColumn(format="%d"),
                "Orders": st.column_config.NumberColumn(format="%d"),
                "Custs": st.column_config.NumberColumn(format="%d"),
                "Avg £": st.column_config.NumberColumn(format="£%,.2f"),
            },
        )

    st.divider()
    render_section_header("Export Product Performance")
    render_export_toolbar(
        csv_df=table_df,
        csv_filename="product_performance_filtered.csv",
        excel_sheets={
            "Product Performance": table_df,
            "Top Cancelled SKUs": cancelled_skus,
        },
        excel_filename="product_performance_report.xlsx",
        metadata={
            "Report": "Product Performance",
            "Global Scope": subtitle,
            "Top 10 Products Share (%)": f"{top10_share_pct:.2f}% (top 10 / full eligible revenue)",
            "SKUs Displayed (Local)": f"{len(table_df):,} of {total_skus:,}",
            "Cancellation Disclosure": EXCLUSION_CANCELLATION_DISCLOSURE,
        },
        currency_cols=("revenue", "avg_realized_price", "cancelled_value"),
        pct_cols=("revenue_share_pct", "cumulative_revenue_pct"),
        int_cols=("units_sold", "orders", "identified_customers", "cancelled_invoices", "cancelled_lines", "cancelled_units"),
        key_prefix="p3_export",
    )
