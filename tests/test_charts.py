"""Unit tests verifying all M5 Plotly chart builders handle realistic and empty data."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from config import COLORS
from src.analytics import cohort, metrics, rfm
from src.ui import charts


def _sample_tx() -> pd.DataFrame:
    rows = [
        ("I1", "S1", "HEART HOLDER", "C1", "United Kingdom", "2011-09-10 10:00:00", "2011-09", 5, 10, 4, 5.0, 20.0, 0, 0, 0),
        ("I2", "S2", "LANTERN", "C1", "United Kingdom", "2011-10-12 11:00:00", "2011-10", 2, 11, 2, 15.0, 30.0, 0, 0, 0),
        ("I3", "S1", "HEART HOLDER", "C2", "France", "2011-11-15 14:00:00", "2011-11", 1, 14, 10, 5.0, 50.0, 0, 0, 0),
        ("I4", "S3", "MUG", None, "France", "2011-12-09 09:00:00", "2011-12", 4, 9, 2, 4.0, 8.0, 1, 0, 1),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "invoice_no",
            "stock_code",
            "description",
            "customer_id",
            "country",
            "invoice_date",
            "invoice_month",
            "day_of_week",
            "hour_of_day",
            "quantity",
            "unit_price",
            "line_revenue",
            "is_guest",
            "is_non_product",
            "is_partial_month",
        ],
    )


def test_all_charts_return_valid_figures_on_data_and_empty_inputs() -> None:
    tx = _sample_tx()
    empty_tx = tx.iloc[0:0].copy()
    excl = pd.DataFrame(
        [("C99", "S1", "HEART HOLDER", -2, 5.0, 10.0, "cancelled_invoice")],
        columns=["invoice_no", "stock_code", "description", "quantity", "unit_price", "abs_line_value", "exclusion_reason"],
    )
    empty_excl = excl.iloc[0:0].copy()

    for dataset, ex_df in [(tx, excl), (empty_tx, empty_excl)]:
        monthly = metrics.compute_monthly_trends(dataset)
        country = metrics.compute_country_performance(dataset)
        uk_split = metrics.compute_uk_vs_international(dataset)
        products = metrics.compute_product_performance(dataset)
        heatmap = metrics.compute_demand_heatmap(dataset)
        cancel_skus = metrics.compute_top_cancelled_skus(ex_df)
        rfm_res = rfm.compute_rfm_analysis(dataset)
        freq_dist = rfm.compute_order_frequency_distribution(rfm_res.rfm_table)
        cohort_res = cohort.compute_cohort_analysis(
            dataset,
            start_date="2011-09-01",
            end_date="2011-12-09",
            dataset_min_date="2011-09-01",
            dataset_max_date="2011-12-09",
        )

        figs = [
            charts.fig_monthly_combo(monthly, metric="revenue"),
            charts.fig_monthly_combo(monthly, metric="orders"),
            charts.fig_mom_growth(monthly),
            charts.fig_uk_donut(uk_split),
            charts.fig_top_countries(country, exclude_uk=False),
            charts.fig_top_countries(country, exclude_uk=True),
            charts.fig_demand_heatmap(heatmap),
            charts.fig_rfm_segment_bars(rfm_res.segment_summary, mode="share"),
            charts.fig_rfm_segment_bars(rfm_res.segment_summary, mode="revenue"),
            charts.fig_repeat_comparison(rfm_res.repeat_vs_onetime),
            charts.fig_rfm_scatter(rfm_res.rfm_table, cap_p99=True),
            charts.fig_frequency_distribution(freq_dist),
            charts.fig_score_histogram(rfm_res.rfm_table, "r_score", "Recency Score (R)"),
            charts.fig_top_bottom_products(products, "Top Products"),
            charts.fig_pareto_curve(products),
            charts.fig_price_qty_scatter(products, log_scale=True),
            charts.fig_top_cancelled_skus(cancel_skus),
            charts.fig_cohort_heatmap(cohort_res, metric="retention_pct"),
            charts.fig_cohort_heatmap(cohort_res, metric="active_customers"),
            charts.fig_cohort_heatmap(cohort_res, metric="avg_observed_revenue_per_active"),
            charts.fig_cohort_decay_curves(cohort_res, selected_cohorts=["2011-09"]),
            charts.fig_cohort_repeat_stacked(cohort_res.cohort_repeat_breakdown),
            charts.fig_time_to_second_purchase(
                cohort_res.time_to_second_purchase_days,
                median_days=cohort_res.summary_kpis["median_days_to_second"],
            ),
        ]
        assert all(isinstance(fig, go.Figure) for fig in figs)


def test_monthly_combo_highlights_partial_final_month_in_amber() -> None:
    monthly = metrics.compute_monthly_trends(_sample_tx())
    fig = charts.fig_monthly_combo(monthly, metric="revenue")
    bar_trace = fig.data[0]
    assert list(bar_trace.marker.color)[-1] == COLORS["amber"]
    assert list(bar_trace.marker.color)[0] == COLORS["primary"]
    assert any("Incomplete" in str(a.text) for a in fig.layout.annotations)
