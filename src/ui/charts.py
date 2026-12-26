"""Standardized Plotly chart builders using the white-and-green SaaS palette (pure Python)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config import (
    CHART_COLOR_SCALE_GREEN,
    COLORS,
    RFM_SEGMENT_ORDER,
    SEGMENT_COLORS,
)

_DAY_LABELS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
_ABC_COLORS = {
    "A": COLORS["primary_dark"],
    "B": COLORS["accent"],
    "C": "#94A3B8",
}


def _apply_base_layout(
    fig: go.Figure,
    title: str = "",
    height: int = 360,
    show_legend: bool = True,
) -> go.Figure:
    top_margin = 72 if (title and show_legend) else (46 if title else 24)
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=14, color=COLORS["slate"]),
            x=0.0,
            xanchor="left",
            y=0.97,
            yanchor="top",
        ),
        height=height,
        paper_bgcolor=COLORS["bg"],
        plot_bgcolor=COLORS["bg"],
        font=dict(family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", color=COLORS["slate_mid"], size=11),
        margin=dict(l=16, r=16, t=top_margin, b=28),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            font=dict(size=10),
        ),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=COLORS["border"], font=dict(color=COLORS["slate"], size=11)),
    )
    fig.update_xaxes(showgrid=False, linecolor=COLORS["border"], tickfont=dict(size=10))
    fig.update_yaxes(gridcolor="#EDF2EE", zerolinecolor=COLORS["border"], linecolor=COLORS["bg"], tickfont=dict(size=10))
    return fig


def _empty_figure(title: str, message: str = "No data matches the active filters.", height: int = 320) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(size=12, color=COLORS["muted"]),
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return _apply_base_layout(fig, title=title, height=height, show_legend=False)


def _truncate(text: str, limit: int = 34) -> str:
    s = str(text)
    return s if len(s) <= limit else s[: limit - 1] + "…"


def fig_monthly_combo(
    monthly_df: pd.DataFrame,
    metric: str = "revenue",
    show_rolling_avg: bool = True,
) -> go.Figure:
    """Monthly bar + order line combo highlighting incomplete months in amber."""
    if monthly_df.empty:
        return _empty_figure("Monthly Performance Trend")

    metric_cfg = {
        "revenue": ("Revenue (£)", "£%{y:,.2f}"),
        "orders": ("Orders", "%{y:,.0f}"),
        "units_sold": ("Units Sold", "%{y:,.0f}"),
    }
    label, hover_fmt = metric_cfg.get(metric, metric_cfg["revenue"])

    is_partial = monthly_df["is_partial_month"] == 1
    bar_colors = [COLORS["amber"] if p else COLORS["primary"] for p in is_partial]
    bar_lines = [dict(color="#92400E", width=1.2) if p else dict(width=0) for p in is_partial]

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=monthly_df["invoice_month"],
            y=monthly_df[metric],
            name=label,
            marker_color=bar_colors,
            marker_line_color=[ln.get("color", COLORS["primary"]) for ln in bar_lines],
            marker_line_width=[ln.get("width", 0) for ln in bar_lines],
            customdata=np.where(is_partial, " (Incomplete Month)", ""),
            hovertemplate=f"%{{x}}%{{customdata}}<br>{label}: {hover_fmt}<extra></extra>",
        ),
        secondary_y=False,
    )

    if metric == "revenue" and show_rolling_avg and monthly_df["rolling_3m_avg_revenue"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=monthly_df["invoice_month"],
                y=monthly_df["rolling_3m_avg_revenue"],
                name="3M Avg (Complete Months)",
                mode="lines+markers",
                line=dict(color=COLORS["primary_dark"], width=2.2, dash="solid"),
                marker=dict(size=5),
                connectgaps=False,
                hovertemplate="%{x}<br>3M Consecutive Avg: £%{y:,.2f}<extra></extra>",
            ),
            secondary_y=False,
        )

    if metric != "orders":
        fig.add_trace(
            go.Scatter(
                x=monthly_df["invoice_month"],
                y=monthly_df["orders"],
                name="Orders",
                mode="lines+markers",
                line=dict(color=COLORS["teal"], width=1.8, dash="dot"),
                marker=dict(size=4),
                hovertemplate="%{x}<br>Orders: %{y:,.0f}<extra></extra>",
            ),
            secondary_y=True,
        )

    if is_partial.any():
        p_row = monthly_df.loc[is_partial].iloc[-1]
        fig.add_annotation(
            x=p_row["invoice_month"],
            y=p_row[metric],
            text="Incomplete",
            showarrow=True,
            arrowhead=2,
            arrowcolor=COLORS["amber"],
            font=dict(size=10, color="#92400E"),
            bgcolor="#FFFBEB",
            bordercolor=COLORS["amber"],
            borderwidth=1,
            borderpad=2,
            ay=-34,
        )

    _apply_base_layout(fig, title=f"Monthly {label} Trend", height=390)
    fig.update_yaxes(title_text=label, secondary_y=False, tickprefix="£" if metric == "revenue" else "")
    fig.update_yaxes(
        title_text="Orders" if metric != "orders" else "",
        secondary_y=True,
        showgrid=False,
        rangemode="tozero",
        tickformat=",.0f",
    )
    return fig


def fig_mom_growth(monthly_df: pd.DataFrame) -> go.Figure:
    """Diverging bar chart for MoM growth across consecutive complete months only."""
    complete = monthly_df.loc[
        (monthly_df["is_partial_month"] == 0) & monthly_df["mom_growth_pct"].notna()
    ]
    if complete.empty:
        return _empty_figure(
            "Month-over-Month Growth (%)",
            "Need at least two consecutive complete calendar months.",
            height=330,
        )

    colors = [COLORS["primary_mid"] if v >= 0 else COLORS["coral"] for v in complete["mom_growth_pct"]]
    fig = go.Figure(
        go.Bar(
            x=complete["invoice_month"],
            y=complete["mom_growth_pct"],
            marker_color=colors,
            hovertemplate="%{x}<br>MoM Growth: %{y:+.1f}%<extra></extra>",
            name="MoM %",
        )
    )
    fig.add_hline(y=0, line_color=COLORS["slate_mid"], line_width=1)
    _apply_base_layout(fig, title="MoM Revenue Growth % (Complete Consecutive Months)", height=330, show_legend=False)
    fig.update_yaxes(ticksuffix="%")
    return fig


def fig_uk_donut(uk_split_df: pd.DataFrame) -> go.Figure:
    """Donut chart comparing United Kingdom vs. International revenue share."""
    if uk_split_df.empty or uk_split_df["revenue"].sum() <= 0:
        return _empty_figure("UK vs. International Share", height=290)

    color_map = {"United Kingdom": COLORS["primary_dark"], "International": COLORS["accent"]}
    total_rev = float(uk_split_df["revenue"].sum())
    fig = go.Figure(
        go.Pie(
            labels=uk_split_df["market"],
            values=uk_split_df["revenue"],
            hole=0.62,
            marker=dict(colors=[color_map.get(m, COLORS["teal"]) for m in uk_split_df["market"]]),
            textinfo="label+percent",
            textfont=dict(size=11),
            hovertemplate="%{label}<br>Revenue: £%{value:,.2f}<br>Share: %{percent}<extra></extra>",
        )
    )
    center_lbl = f"£{total_rev / 1_000_000:.2f}M" if total_rev >= 1_000_000 else f"£{total_rev:,.0f}"
    fig.add_annotation(
        text=f"<b>{center_lbl}</b><br><span style='font-size:10px;color:#6B7280'>Total</span>",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=14, color=COLORS["primary_dark"]),
    )
    return _apply_base_layout(fig, title="UK vs. International Revenue", height=290, show_legend=False)


def fig_top_countries(country_df: pd.DataFrame, top_n: int = 10, exclude_uk: bool = False) -> go.Figure:
    """Horizontal bar chart of top revenue countries."""
    df = country_df.loc[~country_df["is_uk"]] if exclude_uk else country_df
    df = df.head(top_n).sort_values("revenue", ascending=True)
    if df.empty:
        return _empty_figure("Top Countries by Revenue", height=330)

    title = f"Top {len(df)} International Countries (Ex-UK)" if exclude_uk else f"Top {len(df)} Countries by Revenue"
    fig = go.Figure(
        go.Bar(
            x=df["revenue"],
            y=df["country"],
            orientation="h",
            marker_color=COLORS["primary"],
            customdata=np.column_stack([df["orders"], df["revenue_share_pct"]]),
            hovertemplate=(
                "%{y}<br>Revenue: £%{x:,.2f}<br>"
                "Orders: %{customdata[0]:,.0f}<br>Share: %{customdata[1]:.1f}%<extra></extra>"
            ),
        )
    )
    _apply_base_layout(fig, title=title, height=330, show_legend=False)
    fig.update_xaxes(tickprefix="£", showgrid=True, gridcolor="#EDF2EE")
    fig.update_yaxes(showgrid=False)
    return fig


def fig_demand_heatmap(heatmap_df: pd.DataFrame) -> go.Figure:
    """7x24 weekday x hour heatmap counting distinct invoices per slot."""
    if heatmap_df.empty or int(heatmap_df.to_numpy().sum()) == 0:
        return _empty_figure("Shopping Demand Pattern (Day × Hour)", height=310)

    y_labels = [_DAY_LABELS[i] for i in heatmap_df.index]
    x_labels = [f"{int(h):02d}:00" for h in heatmap_df.columns]
    fig = go.Figure(
        go.Heatmap(
            z=heatmap_df.to_numpy(),
            x=x_labels,
            y=y_labels,
            colorscale=CHART_COLOR_SCALE_GREEN,
            hovertemplate="%{y} at %{x}<br>Distinct Orders in Slot: %{z:,.0f}<extra></extra>",
            colorbar=dict(title="Orders", thickness=12),
        )
    )
    _apply_base_layout(fig, title="Shopping Demand Pattern — Distinct Invoices per Weekday/Hour Slot", height=310, show_legend=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False)
    return fig


def fig_rfm_segment_bars(segment_summary_df: pd.DataFrame, mode: str = "share") -> go.Figure:
    """RFM segment comparison showing share % (customers vs. revenue) or total revenue £."""
    if segment_summary_df.empty or segment_summary_df["customer_count"].sum() == 0:
        return _empty_figure("RFM Segment Contribution", height=360)

    ordered = segment_summary_df.set_index("segment").reindex(list(RFM_SEGMENT_ORDER)).dropna(how="all").reset_index()
    fig = go.Figure()
    if mode == "revenue":
        fig.add_trace(
            go.Bar(
                x=ordered["segment"],
                y=ordered["total_historical_revenue"],
                marker_color=[SEGMENT_COLORS.get(s, COLORS["primary"]) for s in ordered["segment"]],
                customdata=np.column_stack([ordered["customer_count"], ordered["revenue_share_pct"]]),
                hovertemplate=(
                    "%{x}<br>Historical Revenue: £%{y:,.2f}<br>"
                    "Customers: %{customdata[0]:,.0f}<br>Revenue Share: %{customdata[1]:.1f}%<extra></extra>"
                ),
            )
        )
        _apply_base_layout(fig, title="Historical Revenue by RFM Segment", height=360, show_legend=False)
        fig.update_yaxes(tickprefix="£")
    else:
        fig.add_trace(
            go.Bar(
                x=ordered["segment"],
                y=ordered["customer_share_pct"],
                name="Customer Share %",
                marker_color=COLORS["accent_soft"],
                hovertemplate="%{x}<br>Customer Share: %{y:.1f}%<extra></extra>",
            )
        )
        fig.add_trace(
            go.Bar(
                x=ordered["segment"],
                y=ordered["revenue_share_pct"],
                name="Historical Revenue Share %",
                marker_color=COLORS["primary_dark"],
                hovertemplate="%{x}<br>Revenue Share: %{y:.1f}%<extra></extra>",
            )
        )
        fig.update_layout(barmode="group")
        _apply_base_layout(fig, title="RFM Segments: Customer Share vs. Revenue Share", height=360)
        fig.update_yaxes(ticksuffix="%")
    return fig


def fig_repeat_comparison(repeat_df: pd.DataFrame) -> go.Figure:
    """Grouped bar comparing Repeat vs. One-Time buyers across customers, orders, and revenue."""
    if repeat_df.empty or repeat_df["customer_count"].sum() == 0:
        return _empty_figure("Repeat vs. One-Time Customers", height=360)

    metrics_list = [
        ("customer_share_pct", "Customers %"),
        ("order_share_pct", "Orders %"),
        ("revenue_share_pct", "Historical Revenue %"),
    ]
    x_labels = [lbl for _, lbl in metrics_list]
    color_map = {"Repeat Customers": COLORS["primary_dark"], "One-Time Customers": COLORS["accent_soft"]}

    fig = go.Figure()
    for row in repeat_df.itertuples(index=False):
        y_vals = [getattr(row, col) for col, _ in metrics_list]
        fig.add_trace(
            go.Bar(
                x=x_labels,
                y=y_vals,
                name=row.customer_type,
                marker_color=color_map.get(row.customer_type, COLORS["teal"]),
                text=[f"{v:.1f}%" for v in y_vals],
                textposition="outside",
                hovertemplate=f"{row.customer_type}<br>%{{x}}: %{{y:.1f}}%<extra></extra>",
            )
        )
    fig.update_layout(barmode="group")
    _apply_base_layout(fig, title="Repeat vs. One-Time Buyer Share", height=360)
    fig.update_yaxes(ticksuffix="%", range=[0, 112])
    return fig


def fig_rfm_scatter(rfm_df: pd.DataFrame, cap_p99: bool = True) -> go.Figure:
    """Recency vs. Historical Revenue bubble scatter colored by segment."""
    if rfm_df.empty:
        return _empty_figure("Recency vs. Historical Revenue", "No customers match local filters.", height=380)

    plot_df = rfm_df.copy()
    title = "Recency vs. Historical Revenue"
    if cap_p99 and len(plot_df) >= 20:
        cap = float(plot_df["monetary_value"].quantile(0.99))
        plot_df["y_plot"] = plot_df["monetary_value"].clip(upper=cap)
        title += " (99th Percentile Visual Cap)"
    else:
        plot_df["y_plot"] = plot_df["monetary_value"]

    fig = go.Figure()
    max_freq = max(int(plot_df["frequency_orders"].max()), 1)
    for seg in RFM_SEGMENT_ORDER:
        seg_df = plot_df.loc[plot_df["segment"] == seg]
        if seg_df.empty:
            continue
        sizes = np.clip(6.0 + 22.0 * np.sqrt(seg_df["frequency_orders"] / max_freq), 6.0, 28.0)
        fig.add_trace(
            go.Scatter(
                x=seg_df["recency_days"],
                y=seg_df["y_plot"],
                mode="markers",
                name=seg,
                marker=dict(
                    size=sizes,
                    color=SEGMENT_COLORS.get(seg, COLORS["primary"]),
                    opacity=0.68,
                    line=dict(color="#FFFFFF", width=0.6),
                ),
                customdata=np.column_stack(
                    [
                        seg_df["customer_id"],
                        seg_df["rfm_code"],
                        seg_df["frequency_orders"],
                        seg_df["monetary_value"],
                    ]
                ),
                hovertemplate=(
                    f"<b>{seg}</b><br>"
                    "CustomerID: %{customdata[0]}<br>"
                    "RFM Code: %{customdata[1]}<br>"
                    "Recency: %{x:,.0f} days<br>"
                    "Orders: %{customdata[2]:,.0f}<br>"
                    "Historical Revenue: £%{customdata[3]:,.2f}<extra></extra>"
                ),
            )
        )
    _apply_base_layout(fig, title=title, height=380)
    fig.update_xaxes(title_text="Recency (Days Since Last Purchase)", showgrid=True, gridcolor="#EDF2EE")
    fig.update_yaxes(title_text="Historical Revenue (£)", tickprefix="£")
    return fig


def fig_frequency_distribution(freq_dist_df: pd.DataFrame) -> go.Figure:
    """Bar chart of customer counts bucketed by RFM_FREQUENCY_BINS."""
    if freq_dist_df.empty:
        return _empty_figure("Order Frequency Distribution", height=380)

    fig = go.Figure(
        go.Bar(
            x=freq_dist_df["order_bucket"],
            y=freq_dist_df["customer_count"],
            marker_color=COLORS["primary"],
            customdata=freq_dist_df["customer_share_pct"],
            text=[f"{int(v):,}" for v in freq_dist_df["customer_count"]],
            textposition="outside",
            hovertemplate="%{x}<br>Customers: %{y:,.0f} (%{customdata:.1f}%)<extra></extra>",
        )
    )
    _apply_base_layout(fig, title="Order Frequency Distribution", height=380, show_legend=False)
    fig.update_yaxes(title_text="Customers")
    return fig


def fig_score_histogram(rfm_df: pd.DataFrame, score_col: str, subtitle: str) -> go.Figure:
    """Compact 1–5 RFM score count bar chart (no claims of forced equality/balance)."""
    if rfm_df.empty:
        return _empty_figure(subtitle, height=220)

    counts = rfm_df[score_col].value_counts().reindex([1, 2, 3, 4, 5], fill_value=0)
    fig = go.Figure(
        go.Bar(
            x=[str(i) for i in counts.index],
            y=counts.values,
            marker_color=COLORS["teal"],
            text=[f"{int(v):,}" for v in counts.values],
            textposition="outside",
            hovertemplate=f"{subtitle} = %{{x}}<br>Customers: %{{y:,.0f}}<extra></extra>",
        )
    )
    _apply_base_layout(fig, title=subtitle, height=230, show_legend=False)
    fig.update_xaxes(title_text="Score (1–5)")
    fig.update_yaxes(title_text="Customers")
    return fig


def fig_top_bottom_products(
    prod_df: pd.DataFrame,
    title: str,
    metric: str = "revenue",
    bar_color: str | None = None,
) -> go.Figure:
    """Horizontal bar chart for Top-N or Bottom-N product slices."""
    if prod_df.empty:
        return _empty_figure(title, "No products match the display filters.", height=360)

    df = prod_df.sort_values(metric, ascending=True).copy()
    df["label"] = df["stock_code"].astype(str) + " · " + df["description"].map(_truncate)
    hover_fmt = "£%{x:,.2f}" if metric == "revenue" else "%{x:,.0f}"
    metric_label = {"revenue": "Revenue", "units_sold": "Units Sold", "orders": "Orders"}.get(metric, metric)

    fig = go.Figure(
        go.Bar(
            x=df[metric],
            y=df["label"],
            orientation="h",
            marker_color=bar_color or COLORS["primary"],
            customdata=np.column_stack([df["description"], df["abc_class"], df["revenue_share_pct"]]),
            hovertemplate=(
                "%{customdata[0]}<br>"
                f"{metric_label}: {hover_fmt}<br>"
                "ABC Class: %{customdata[1]}<br>"
                "Full-Pop Share: %{customdata[2]:.2f}%<extra></extra>"
            ),
        )
    )
    _apply_base_layout(fig, title=title, height=360, show_legend=False)
    fig.update_xaxes(tickprefix="£" if metric == "revenue" else "", showgrid=True, gridcolor="#EDF2EE")
    fig.update_yaxes(showgrid=False)
    return fig


def fig_pareto_curve(product_df: pd.DataFrame) -> go.Figure:
    """Pareto / ABC cumulative revenue curve across the full eligible SKU population."""
    if product_df.empty:
        return _empty_figure("Pareto / ABC Concentration Curve", height=360)

    df = product_df.sort_values(["revenue", "stock_code"], ascending=[False, True]).reset_index(drop=True)
    n_skus = len(df)
    # Sample evenly if > 800 SKUs for crisp rendering while preserving endpoints
    if n_skus > 800:
        idx = np.unique(np.linspace(0, n_skus - 1, 800, dtype=int))
        plot_df = df.iloc[idx].copy()
        plot_df["sku_pct"] = ((idx + 1) / n_skus) * 100.0
    else:
        plot_df = df.copy()
        plot_df["sku_pct"] = ((np.arange(n_skus) + 1) / n_skus) * 100.0

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=plot_df["sku_pct"],
            y=plot_df["cumulative_revenue_pct"],
            mode="lines",
            name="Cumulative Revenue %",
            line=dict(color=COLORS["primary_dark"], width=2.4),
            fill="tozeroy",
            fillcolor="rgba(34, 197, 94, 0.14)",
            hovertemplate="%{x:.1f}% of SKUs<br>Cumulative Revenue: %{y:.1f}%<extra></extra>",
        )
    )
    fig.add_hline(
        y=80,
        line_dash="dash",
        line_color=COLORS["primary"],
        annotation_text="Class A (80%)",
        annotation_position="bottom right",
    )
    fig.add_hline(
        y=95,
        line_dash="dot",
        line_color=COLORS["amber"],
        annotation_text="Class B (95%)",
        annotation_position="top left",
    )
    _apply_base_layout(fig, title="Pareto / ABC Concentration Curve (Full Population)", height=360, show_legend=False)
    fig.update_xaxes(title_text="% of Eligible SKUs (Ranked by Revenue)", ticksuffix="%", showgrid=True, gridcolor="#EDF2EE")
    fig.update_yaxes(title_text="Cumulative Revenue %", ticksuffix="%", range=[0, 108])
    return fig


def fig_price_qty_scatter(product_df: pd.DataFrame, log_scale: bool = True) -> go.Figure:
    """Avg realized unit price vs. units sold scatter colored by ABC class."""
    if product_df.empty:
        return _empty_figure("Realized Price vs. Units Sold", height=360)

    fig = go.Figure()
    for abc in ("A", "B", "C"):
        sub = product_df.loc[product_df["abc_class"] == abc]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["units_sold"],
                y=sub["avg_realized_price"],
                mode="markers",
                name=f"Class {abc}",
                marker=dict(size=6, color=_ABC_COLORS[abc], opacity=0.65),
                customdata=np.column_stack([sub["stock_code"], sub["description"], sub["revenue"], sub["orders"]]),
                hovertemplate=(
                    "%{customdata[0]} — %{customdata[1]}<br>"
                    "Units: %{x:,.0f}<br>Avg Price: £%{y:,.2f}<br>"
                    "Revenue: £%{customdata[2]:,.2f}<br>Orders: %{customdata[3]:,.0f}<extra></extra>"
                ),
            )
        )
    _apply_base_layout(fig, title="Avg Realized Price vs. Units Sold", height=360)
    fig.update_xaxes(
        title_text="Units Sold",
        type="log" if log_scale else "linear",
        showgrid=True,
        gridcolor="#EDF2EE",
    )
    fig.update_yaxes(
        title_text="Avg Realized Unit Price (£)",
        type="log" if log_scale else "linear",
        tickprefix="£",
        dtick=1 if log_scale else None,
    )
    return fig


def fig_top_cancelled_skus(cancelled_sku_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar of top SKUs from 'C'-prefixed cancelled_invoice lines only."""
    if cancelled_sku_df.empty:
        return _empty_figure(
            "Top Cancelled-Invoice SKUs ('C' Prefix)",
            "No 'C'-prefixed cancelled invoice records in the active scope.",
            height=330,
        )

    df = cancelled_sku_df.sort_values("cancelled_value", ascending=True).copy()
    df["label"] = df["stock_code"].astype(str) + " · " + df["description"].map(_truncate)
    fig = go.Figure(
        go.Bar(
            x=df["cancelled_value"],
            y=df["label"],
            orientation="h",
            marker_color=COLORS["coral"],
            customdata=np.column_stack([df["description"], df["cancelled_invoices"], df["cancelled_units"]]),
            hovertemplate=(
                "%{customdata[0]}<br>Cancelled Value: £%{x:,.2f}<br>"
                "Distinct Cancelled Invoices: %{customdata[1]:,.0f}<br>"
                "Abs Units: %{customdata[2]:,.0f}<extra></extra>"
            ),
        )
    )
    _apply_base_layout(fig, title="Top Cancelled-Invoice SKUs ('C' Prefix Credit Memos)", height=330, show_legend=False)
    fig.update_xaxes(tickprefix="£", showgrid=True, gridcolor="#EDF2EE")
    fig.update_yaxes(showgrid=False)
    return fig


def fig_cohort_heatmap(
    cohort_res: object,
    metric: str = "retention_pct",
    visible_cohorts: list[str] | None = None,
) -> go.Figure:
    """Annotated cohort retention matrix with '*' marking partially observed cells."""
    retention_df = cohort_res.retention_pct_matrix
    if retention_df.empty:
        return _empty_figure("Monthly Cohort Retention Matrix", "No identified customers in the active scope.", height=400)

    metric_map = {
        "retention_pct": (
            cohort_res.retention_pct_matrix,
            "Monthly Cohort Retention (%) — '*' marks incomplete month cell",
            "Retention %",
            lambda v, p: f"{v:.1f}%{'*' if p else ''}",
        ),
        "active_customers": (
            cohort_res.active_customers_matrix,
            "Monthly Cohort Active Customers — '*' marks incomplete month cell",
            "Active",
            lambda v, p: f"{int(round(v)):,}{'*' if p else ''}",
        ),
        "avg_observed_revenue_per_active": (
            cohort_res.avg_observed_rev_matrix,
            "Average Observed Revenue per Active Customer (£) — Not CLV/LTV",
            "£ / Active",
            lambda v, p: f"£{v:,.0f}{'*' if p else ''}",
        ),
    }
    matrix, title, colorbar_title, fmt_fn = metric_map.get(metric, metric_map["retention_pct"])

    cohorts = list(matrix.index)
    if visible_cohorts is not None:
        cohorts = [c for c in cohorts if c in set(visible_cohorts)]
    if not cohorts:
        return _empty_figure(title, "No cohorts selected in the local display filter.", height=400)

    sub_mat = matrix.loc[cohorts]
    sub_mask = cohort_res.partial_cell_mask.loc[cohorts]
    sub_sizes = cohort_res.cohort_sizes.loc[cohorts]
    partial_months = cohort_res.partial_months

    y_labels = [
        f"{c}{'*' if c in partial_months else ''} (n={int(sub_sizes.loc[c]):,})"
        for c in cohorts
    ]
    x_labels = [f"M{int(k)}" for k in sub_mat.columns]

    z_vals = sub_mat.to_numpy(dtype="float64")
    text_grid: list[list[str]] = []
    hover_grid: list[list[str]] = []

    for i, c_month in enumerate(cohorts):
        t_row: list[str] = []
        h_row: list[str] = []
        c_size = int(sub_sizes.loc[c_month])
        for j, k in enumerate(sub_mat.columns):
            val = z_vals[i, j]
            is_part = bool(sub_mask.iloc[i, j])
            if np.isnan(val):
                t_row.append("")
                h_row.append(f"Cohort {c_month} · M{k}<br>No data (out of window / 0 active)")
            else:
                lbl = fmt_fn(float(val), is_part)
                t_row.append(lbl)
                act = cohort_res.active_customers_matrix.loc[c_month, k]
                ret = cohort_res.retention_pct_matrix.loc[c_month, k]
                rev = cohort_res.revenue_matrix.loc[c_month, k]
                part_note = "<br><i>*Incomplete acquisition or activity month</i>" if is_part else ""
                h_row.append(
                    f"Cohort {c_month} (n={c_size:,}) · M{k}<br>"
                    f"Active: {int(round(act)):,}<br>"
                    f"Retention: {ret:.1f}%<br>"
                    f"Observed Rev: £{rev:,.2f}{part_note}"
                )
        text_grid.append(t_row)
        hover_grid.append(h_row)

    # Choose dark/light text contrast cleanly
    fig = go.Figure(
        go.Heatmap(
            z=z_vals,
            x=x_labels,
            y=y_labels,
            colorscale=CHART_COLOR_SCALE_GREEN,
            text=text_grid,
            texttemplate="%{text}",
            textfont=dict(size=9),
            customdata=hover_grid,
            hovertemplate="%{customdata}<extra></extra>",
            colorbar=dict(title=colorbar_title, thickness=12),
            xgap=1,
            ygap=1,
        )
    )
    height = max(380, min(640, 155 + 28 * len(cohorts)))
    _apply_base_layout(fig, title=title, height=height, show_legend=False)
    fig.update_layout(margin=dict(t=84, b=24))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(side="top", showgrid=False)
    return fig


def fig_cohort_decay_curves(
    cohort_res: object,
    selected_cohorts: list[str] | None = None,
) -> go.Figure:
    """Compare selected cohort retention trajectories against complete-month weighted curve."""
    curve = cohort_res.weighted_retention_curve
    ret_mat = cohort_res.retention_pct_matrix
    if ret_mat.empty and curve.empty:
        return _empty_figure("Retention Decay Curves", height=360)

    fig = go.Figure()
    palette = [COLORS["teal"], COLORS["accent"], COLORS["blue_muted"], COLORS["amber"], "#64748B", "#8B5CF6"]

    if selected_cohorts:
        for idx, c_month in enumerate(selected_cohorts):
            if c_month not in ret_mat.index:
                continue
            row = ret_mat.loc[c_month].dropna()
            if row.empty:
                continue
            is_part = c_month in cohort_res.partial_months
            fig.add_trace(
                go.Scatter(
                    x=[f"M{int(k)}" for k in row.index],
                    y=row.values,
                    mode="lines+markers",
                    name=f"{c_month}{'*' if is_part else ''}",
                    line=dict(color=palette[idx % len(palette)], width=1.8, dash="dot" if is_part else "solid"),
                    marker=dict(size=5),
                    hovertemplate=f"Cohort {c_month}{' (Incomplete)' if is_part else ''}<br>%{{x}}: %{{y:.1f}}%<extra></extra>",
                )
            )

    valid_curve = curve.loc[curve["weighted_retention_pct"].notna()]
    if not valid_curve.empty:
        fig.add_trace(
            go.Scatter(
                x=[f"M{int(k)}" for k in valid_curve["cohort_index"]],
                y=valid_curve["weighted_retention_pct"],
                mode="lines+markers",
                name="Weighted Avg (Complete)",
                line=dict(color=COLORS["primary_dark"], width=3.0),
                marker=dict(size=6),
                customdata=np.column_stack(
                    [valid_curve["eligible_cohort_count"], valid_curve["eligible_cohort_size_sum"]]
                ),
                hovertemplate=(
                    "Weighted Avg (Complete Months)<br>%{x}: %{y:.1f}%<br>"
                    "Eligible cohorts: %{customdata[0]:,.0f} (n=%{customdata[1]:,.0f})<extra></extra>"
                ),
            )
        )

    _apply_base_layout(fig, title="Retention Decay Curves", height=495)
    fig.update_layout(
        margin=dict(t=48, b=175),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.28,
            xanchor="left",
            x=0.0,
            font=dict(size=10),
        ),
    )
    fig.update_yaxes(title_text="Retention %", ticksuffix="%", range=[0, 105])
    fig.update_xaxes(title_text="Months Since Acquisition")
    return fig


def fig_cohort_repeat_stacked(repeat_df: pd.DataFrame) -> go.Figure:
    """100% stacked bar comparing Repeat vs. One-Time rate by acquisition cohort."""
    if repeat_df.empty:
        return _empty_figure("Repeat vs. One-Time by Cohort", height=360)

    x_labels = [
        f"{r.cohort_month}{'*' if r.is_partial_cohort else ''}"
        for r in repeat_df.itertuples(index=False)
    ]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=x_labels,
            y=repeat_df["repeat_rate_pct"],
            name="Repeat (2+ Orders)",
            marker_color=COLORS["primary_dark"],
            customdata=repeat_df["repeat_customers"],
            hovertemplate="%{x}<br>Repeat: %{y:.1f}% (%{customdata:,.0f} customers)<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=x_labels,
            y=repeat_df["one_time_rate_pct"],
            name="One-Time (1 Order)",
            marker_color=COLORS["accent_soft"],
            customdata=repeat_df["one_time_customers"],
            hovertemplate="%{x}<br>One-Time: %{y:.1f}% (%{customdata:,.0f} customers)<extra></extra>",
        )
    )
    fig.update_layout(barmode="stack")
    _apply_base_layout(fig, title="Repeat vs. One-Time Share by Cohort", height=360)
    fig.update_yaxes(ticksuffix="%", range=[0, 105])
    fig.update_xaxes(tickangle=-30)
    return fig


def fig_time_to_second_purchase(days_series: pd.Series, median_days: float | None = None) -> go.Figure:
    """Histogram of calendar days between 1st and 2nd distinct orders (repeat buyers only)."""
    if days_series.empty:
        return _empty_figure(
            "Time to Second Purchase (Repeat Buyers Only)",
            "No repeat customers with 2+ distinct orders in the active scope.",
            height=310,
        )

    fig = go.Figure(
        go.Histogram(
            x=days_series.values,
            nbinsx=35,
            marker_color=COLORS["primary"],
            hovertemplate="Days to 2nd order: %{x}<br>Repeat Customers: %{y:,.0f}<extra></extra>",
            name="Repeat Customers",
        )
    )
    if median_days is not None:
        fig.add_vline(
            x=median_days,
            line_dash="dash",
            line_color=COLORS["amber"],
            line_width=2,
            annotation_text=f"Median: {median_days:.0f} d",
            annotation_position="top right",
            annotation_font=dict(size=10, color="#92400E"),
        )
    _apply_base_layout(fig, title="Time to Second Purchase — Distinct Orders (Repeat Buyers Only)", height=310, show_legend=False)
    fig.update_xaxes(title_text="Calendar Days Between 1st & 2nd Distinct Order", showgrid=True, gridcolor="#EDF2EE")
    fig.update_yaxes(title_text="Repeat Customers")
    return fig


def fig_insight_status_summary(insights_df: pd.DataFrame) -> go.Figure:
    """Horizontal stacked bar showing Phase 1 rule counts by category and 4 standard statuses.

    Reads precomputed fields from `InsightReport.to_dataframe()` without duplicating rule logic
    or mutating the caller's DataFrame. Positive highlights remain inside status='Info'.
    """
    title = "Rules by Category & Status"
    required_cols = {"category", "status"}
    if insights_df.empty or not required_cols.issubset(insights_df.columns):
        return _empty_figure(title, "No evaluated insight rules match the active scope.", height=340)

    status_order = ("Warning", "Info", "Healthy", "Skipped")
    status_colors = {
        "Warning": COLORS["amber"],
        "Info": COLORS["teal"],
        "Healthy": COLORS["primary"],
        "Skipped": "#94A3B8",
    }
    canonical_categories = (
        "Market & Revenue",
        "Customers & Retention",
        "Products & Operations",
        "Data Quality & Risk",
    )

    work = insights_df.loc[:, list(insights_df.columns)].copy()
    work["category"] = work["category"].fillna("").astype(str).str.strip()
    work["status"] = work["status"].fillna("").astype(str).str.strip()
    work = work.loc[(work["category"] != "") & (work["status"].isin(status_order))]
    if work.empty:
        return _empty_figure(title, "No valid insight statuses available to plot.", height=340)

    has_pos_col = "positive_highlight" in work.columns
    if has_pos_col:
        work["_is_pos"] = work["positive_highlight"].fillna(False).astype(bool) & (work["status"] == "Info")
    else:
        work["_is_pos"] = False

    extra_cats = sorted(c for c in work["category"].unique().tolist() if c not in canonical_categories)
    ordered_cats = [c for c in canonical_categories if c in set(work["category"])] + extra_cats
    # Reverse so the first canonical category displays at the top of horizontal bars
    y_cats = list(reversed(ordered_cats))

    counts = work.groupby(["category", "status"]).size()
    pos_counts = work.loc[work["_is_pos"]].groupby("category").size()

    fig = go.Figure()
    for status in status_order:
        x_vals = [int(counts.get((cat, status), 0)) for cat in y_cats]
        if status == "Info":
            custom = [
                f"{cat} · Info: {cnt} rule(s)"
                + (f" (incl. {int(pos_counts.get(cat, 0))} Positive)" if int(pos_counts.get(cat, 0)) > 0 else "")
                for cat, cnt in zip(y_cats, x_vals)
            ]
            hover = "%{customdata}<extra></extra>"
        else:
            custom = x_vals
            hover = f"%{{y}} · {status}: %{{x:.0f}} rule(s)<extra></extra>"

        fig.add_trace(
            go.Bar(
                y=y_cats,
                x=x_vals,
                name=status,
                orientation="h",
                marker_color=status_colors[status],
                customdata=custom,
                hovertemplate=hover,
            )
        )

    max_total = int(work.groupby("category").size().max())
    fig.update_layout(barmode="stack")
    _apply_base_layout(fig, title=title, height=340, show_legend=True)
    fig.update_xaxes(
        title_text="Rule Count",
        dtick=1,
        range=[0, max(1, max_total) + 0.6],
        showgrid=True,
        gridcolor="#EDF2EE",
    )
    fig.update_yaxes(automargin=True, showgrid=False)
    fig.update_layout(margin=dict(l=16, r=18, t=86, b=42))
    return fig


def fig_threshold_comparison(comparison_df: pd.DataFrame) -> go.Figure:
    """Bullet-style comparison of Observed % vs. Threshold % for the 7 adjustable rules.

    Reads precomputed rows from `InsightReport.threshold_comparison_dataframe()` without
    computing thresholds, reclassifying statuses, or mutating the input DataFrame.
    """
    title = "Adjustable Threshold Rules — Observed vs. Threshold (%)"
    required_cols = {"rule_id", "label", "observed_pct", "threshold_pct", "status"}
    if comparison_df.empty or not required_cols.issubset(comparison_df.columns):
        return _empty_figure(title, "No adjustable threshold data available to plot.", height=360)

    status_colors = {
        "Warning": COLORS["amber"],
        "Info": COLORS["teal"],
        "Healthy": COLORS["primary"],
        "Skipped": "#94A3B8",
    }
    short_label_map = {
        "R01": "Top Country",
        "R05": "Top 10% Cust",
        "R07": "M1 Retention",
        "R09": "At Risk Rev",
        "R10": "Top 10 SKU",
        "R13": "Cancelled Val",
        "R15": "Guest Rev",
    }

    work = comparison_df.loc[:, list(comparison_df.columns)].copy()
    obs_num = pd.to_numeric(work["observed_pct"], errors="coerce")
    th_num = pd.to_numeric(work["threshold_pct"], errors="coerce")
    obs_finite = obs_num.where(np.isfinite(obs_num), np.nan)
    th_finite = th_num.where(np.isfinite(th_num), np.nan)

    if obs_finite.isna().all() and th_finite.isna().all():
        return _empty_figure(title, "No finite observed or threshold percentages to display.", height=360)

    rid_list = work["rule_id"].fillna("").astype(str).str.strip().tolist()
    short_ids = [rid.split("_", 1)[0] for rid in rid_list]
    labels_list = work["label"].fillna("").astype(str).str.strip().tolist()
    statuses_list = work["status"].fillna("Skipped").astype(str).str.strip().tolist()
    skips_list = (
        work["skip_reason"].fillna("").astype(str).str.strip().tolist()
        if "skip_reason" in work.columns
        else [""] * len(work)
    )
    obs_raw = obs_finite.tolist()
    th_raw = th_finite.tolist()

    # Reverse so the highest-priority rule from InsightReport.items sits at the top
    rid_list.reverse()
    short_ids.reverse()
    labels_list.reverse()
    statuses_list.reverse()
    skips_list.reverse()
    obs_raw.reverse()
    th_raw.reverse()

    obs_vals = [None if pd.isna(v) else float(v) for v in obs_raw]
    th_vals = [None if pd.isna(v) else float(v) for v in th_raw]
    y_labels = [
        f"{sid} · {short_label_map.get(sid, _truncate(lbl, 16))}"
        + (" (Skipped)" if st == "Skipped" or ov is None else "")
        for sid, lbl, st, ov in zip(short_ids, labels_list, statuses_list, obs_vals)
    ]
    bar_colors = [status_colors.get(s, "#94A3B8") for s in statuses_list]

    obs_hover = []
    th_hover = []
    for rid, lbl, ov, tv, st, sk in zip(rid_list, labels_list, obs_vals, th_vals, statuses_list, skips_list):
        obs_txt = "—" if ov is None else f"{ov:.2f}%"
        th_txt = "—" if tv is None else f"{tv:.1f}%"
        extra = f"<br>Reason: {sk}" if (st == "Skipped" and sk) else ""
        obs_hover.append(
            f"<b>{rid}</b><br>{lbl}<br>Observed: {obs_txt}<br>Threshold: {th_txt}<br>Status: {st}{extra}"
        )
        th_hover.append(
            f"<b>{rid}</b><br>{lbl}<br>Threshold: {th_txt}<br>Observed: {obs_txt}<br>Status: {st}{extra}"
        )

    all_finite = [v for v in (obs_vals + th_vals) if v is not None]
    min_val = min(0.0, min(all_finite))
    max_val = max(100.0, max(all_finite) * 1.08)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=y_labels,
            x=obs_vals,
            name="Observed % (colored by status)",
            orientation="h",
            marker_color=bar_colors,
            width=0.52,
            customdata=obs_hover,
            hovertemplate="%{customdata}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            y=y_labels,
            x=th_vals,
            name="Threshold %",
            mode="markers",
            marker=dict(
                symbol="line-ns-open",
                size=22,
                color=COLORS["slate"],
                line=dict(width=2.6, color=COLORS["slate"]),
            ),
            customdata=th_hover,
            hovertemplate="%{customdata}<extra></extra>",
        )
    )

    _apply_base_layout(fig, title=title, height=360, show_legend=True)
    fig.update_xaxes(
        title_text="Percentage (%)",
        ticksuffix="%",
        range=[min_val, max_val],
        showgrid=True,
        gridcolor="#EDF2EE",
    )
    fig.update_yaxes(automargin=True, showgrid=False)
    fig.update_layout(margin=dict(l=16, r=20, t=86, b=42))
    return fig
