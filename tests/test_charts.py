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


def test_insight_status_summary_counts_positive_hover_edges_and_immutability() -> None:
    sample_df = pd.DataFrame(
        [
            {"rule_id": "R01_GEO", "category": "Market & Revenue", "status": "Warning", "positive_highlight": False},
            {"rule_id": "R02_INTL", "category": "Market & Revenue", "status": "Info", "positive_highlight": False},
            {"rule_id": "R06_REP", "category": "Customers & Retention", "status": "Info", "positive_highlight": True},
            {"rule_id": "R09_RISK", "category": "Customers & Retention", "status": "Healthy", "positive_highlight": False},
            {"rule_id": "R14_CANC", "category": "Data Quality & Risk", "status": "Skipped", "positive_highlight": False},
        ]
    )
    snapshot = sample_df.copy(deep=True)
    fig = charts.fig_insight_status_summary(sample_df)

    # Strict non-mutation check
    pd.testing.assert_frame_equal(sample_df, snapshot)

    assert isinstance(fig, go.Figure)
    assert fig.layout.barmode == "stack"
    assert [t.name for t in fig.data] == ["Warning", "Info", "Healthy", "Skipped"]
    assert fig.layout.xaxis.title.text == "Rule Count"

    trace_by_status = {t.name: t for t in fig.data}
    # Verify exact stacked totals per category
    y_order = list(trace_by_status["Warning"].y)
    assert y_order[0] == "Data Quality & Risk"
    assert y_order[-1] == "Market & Revenue"
    total_plotted = sum(sum(int(v) for v in t.x) for t in fig.data)
    assert total_plotted == 5

    # Positive highlight stays inside Info trace hover text (never a 5th trace)
    info_hover = dict(zip(trace_by_status["Info"].y, trace_by_status["Info"].customdata))
    assert "1 Positive" in info_hover["Customers & Retention"]
    assert "Positive" not in info_hover["Market & Revenue"]

    # Empty, missing columns, and invalid-status-only inputs return clean empty figure
    for bad_df in (
        pd.DataFrame(),
        pd.DataFrame([{"rule_id": "R01"}]),
        pd.DataFrame([{"category": "Market & Revenue", "status": "Unknown"}]),
        pd.DataFrame([{"category": None, "status": "Warning"}]),
    ):
        efig = charts.fig_insight_status_summary(bad_df)
        assert isinstance(efig, go.Figure)
        assert len(efig.data) == 0
        assert len(efig.layout.annotations) == 1


def test_threshold_comparison_handles_data_skipped_zeros_nan_inf_and_immutability() -> None:
    comp_df = pd.DataFrame(
        [
            {"rule_id": "R01_GEO_CONCENTRATION", "label": "Top Country Revenue Share (%)", "observed_pct": 85.14, "threshold_pct": 70.0, "status": "Warning", "skip_reason": ""},
            {"rule_id": "R05_CUSTOMER_CONCENTRATION", "label": "Top 10% Customer Revenue Share (%)", "observed_pct": 0.0, "threshold_pct": 60.0, "status": "Healthy", "skip_reason": ""},
            {"rule_id": "R07_M1_RETENTION", "label": "Weighted M1 Retention Warning (%)", "observed_pct": None, "threshold_pct": 25.0, "status": "Skipped", "skip_reason": "No complete M1 cohorts."},
            {"rule_id": "R09_AT_RISK_REVENUE", "label": "At Risk Segment Revenue Share (%)", "observed_pct": float("inf"), "threshold_pct": 20.0, "status": "Skipped", "skip_reason": "Non-finite value."},
            {"rule_id": "R10_TOP_PRODUCT_CONCENTRATION", "label": "Top 10 SKU Revenue Share (%)", "observed_pct": 9.46, "threshold_pct": 25.0, "status": "Healthy", "skip_reason": ""},
            {"rule_id": "R13_CANCELLATION_VALUE_SHARE", "label": "Cancelled Invoice Value Share Threshold (%)", "observed_pct": 4.44, "threshold_pct": 5.0, "status": "Healthy", "skip_reason": ""},
            {"rule_id": "R15_GUEST_DATA_GAP", "label": "Guest Revenue Share Info (%)", "observed_pct": 14.73, "threshold_pct": 10.0, "status": "Info", "skip_reason": ""},
        ]
    )
    snapshot = comp_df.copy(deep=True)
    fig = charts.fig_threshold_comparison(comp_df)

    # Strict non-mutation check
    pd.testing.assert_frame_equal(comp_df, snapshot)

    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 2
    bar_trace, marker_trace = fig.data
    assert isinstance(bar_trace, go.Bar)
    assert isinstance(marker_trace, go.Scatter)
    assert fig.layout.xaxis.ticksuffix == "%"

    # Reversed ordering places R01 at top (last index)
    assert str(bar_trace.y[-1]).startswith("R01 · ")
    assert "(Skipped)" in str(bar_trace.y[list(bar_trace.y).index(next(y for y in bar_trace.y if str(y).startswith("R07")))])

    # Zero remains 0.0 (not dropped), None/inf become None (no fake 0% bar)
    x_by_prefix = {str(y).split(" · ", 1)[0]: x for y, x in zip(bar_trace.y, bar_trace.x)}
    assert x_by_prefix["R01"] == 85.14
    assert x_by_prefix["R05"] == 0.0
    assert x_by_prefix["R07"] is None
    assert x_by_prefix["R09"] is None

    # Status colors match palette contract
    color_by_prefix = {str(y).split(" · ", 1)[0]: c for y, c in zip(bar_trace.y, bar_trace.marker.color)}
    assert color_by_prefix["R01"] == COLORS["amber"]
    assert color_by_prefix["R10"] == COLORS["primary"]
    assert color_by_prefix["R15"] == COLORS["teal"]
    assert color_by_prefix["R07"] == "#94A3B8"

    # Skipped hover includes explicit skip reason
    hover_by_prefix = {str(y).split(" · ", 1)[0]: h for y, h in zip(bar_trace.y, bar_trace.customdata)}
    assert "No complete M1 cohorts." in hover_by_prefix["R07"]

    # Empty, missing columns, and all-non-finite inputs return clean empty figure
    for bad_df in (
        pd.DataFrame(),
        pd.DataFrame([{"rule_id": "R01"}]),
        pd.DataFrame(
            [{"rule_id": "R01", "label": "X", "observed_pct": float("nan"), "threshold_pct": float("inf"), "status": "Skipped"}]
        ),
    ):
        efig = charts.fig_threshold_comparison(bad_df)
        assert isinstance(efig, go.Figure)
        assert len(efig.data) == 0
        assert len(efig.layout.annotations) == 1


def test_synthesis_charts_accept_phase1_insight_report_dataframes() -> None:
    from src.analytics import insights

    tx = _sample_tx()
    excl = pd.DataFrame(
        [("C99", "S1", "HEART HOLDER", -2, 5.0, 10.0, "cancelled_invoice")],
        columns=["invoice_no", "stock_code", "description", "quantity", "unit_price", "abs_line_value", "exclusion_reason"],
    )
    audit = metrics.compute_exclusion_audit_summary(excl, valid_revenue=float(tx["line_revenue"].sum()))
    kpis = metrics.compute_executive_kpis(
        tx,
        cancelled_value=audit["cancelled_value"],
        cancelled_invoice_count=audit["cancelled_invoice_count"],
    )
    monthly = metrics.compute_monthly_trends(tx)
    peak_m, trough_m = metrics.get_peak_and_trough_complete_months(monthly)
    report = insights.evaluate_business_insights(
        kpis=kpis,
        monthly_df=monthly,
        peak_month=peak_m,
        trough_month=trough_m,
        country_df=metrics.compute_country_performance(tx),
        products_df=metrics.compute_product_performance(tx),
        demand_heatmap=metrics.compute_demand_heatmap(tx),
        exclusion_audit=audit,
        top_cancelled_skus=metrics.compute_top_cancelled_skus(excl),
        rfm_res=rfm.compute_rfm_analysis(tx),
        cohort_res=cohort.compute_cohort_analysis(
            tx,
            start_date="2011-09-01",
            end_date="2011-12-09",
            dataset_min_date="2011-09-01",
            dataset_max_date="2011-12-09",
        ),
        include_non_product=False,
    )

    rep_df = report.to_dataframe()
    cmp_df = report.threshold_comparison_dataframe()
    rep_snap = rep_df.copy(deep=True)
    cmp_snap = cmp_df.copy(deep=True)

    fig_status = charts.fig_insight_status_summary(rep_df)
    fig_cmp = charts.fig_threshold_comparison(cmp_df)

    assert isinstance(fig_status, go.Figure) and len(fig_status.data) == 4
    assert isinstance(fig_cmp, go.Figure) and len(fig_cmp.data) == 2
    assert len(fig_cmp.data[0].y) == 7
    pd.testing.assert_frame_equal(rep_df, rep_snap)
    pd.testing.assert_frame_equal(cmp_df, cmp_snap)
