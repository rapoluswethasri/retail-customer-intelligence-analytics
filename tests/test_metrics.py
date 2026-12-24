"""Unit tests for store-level retail KPIs, trends, Pareto ABC, heatmap, and cancellation metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analytics.metrics import (
    compute_country_performance,
    compute_demand_heatmap,
    compute_exclusion_audit_summary,
    compute_executive_kpis,
    compute_monthly_trends,
    compute_product_performance,
    compute_top_cancelled_skus,
    compute_uk_vs_international,
    get_peak_and_trough_complete_months,
    get_top_and_bottom_products,
)


def _make_tx_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            # 2011-01 complete
            ("INV1", "SKU_A", "Item A", "C1", "United Kingdom", "2011-01-10 10:00:00", "2011-01", 0, 10, 2, 10.0, 20.0, 0, 0, 0),
            # 2011-02 complete
            ("INV2", "SKU_A", "Item A", "C1", "United Kingdom", "2011-02-12 11:00:00", "2011-02", 5, 11, 3, 10.0, 30.0, 0, 0, 0),
            # 2011-03 complete (whale order skews mean vs median!)
            ("INV3", "SKU_B", "Item B", "C2", "France", "2011-03-15 14:00:00", "2011-03", 1, 14, 10, 50.0, 500.0, 0, 0, 0),
            # 2011-03 guest order
            ("INV4", "SKU_C", "Item C", None, "France", "2011-03-20 15:00:00", "2011-03", 6, 15, 1, 10.0, 10.0, 1, 0, 0),
            # 2011-12 incomplete final month
            ("INV5", "SKU_A", "Item A", "C1", "United Kingdom", "2011-12-09 09:00:00", "2011-12", 4, 9, 1, 5.0, 5.0, 0, 0, 1),
        ],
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


def test_executive_kpis_exact_calculations_and_cancellation_value_share() -> None:
    tx = _make_tx_df()
    # cancelled_value = 113.0 -> share = 113 / (565 + 113) * 100
    kpis = compute_executive_kpis(tx, cancelled_value=113.0, cancelled_invoice_count=2)

    assert kpis.total_revenue == pytest.approx(565.0)
    assert kpis.total_orders == 5
    assert kpis.identified_customers == 2
    assert kpis.units_sold == 17
    assert kpis.mean_order_value == pytest.approx(113.0)
    # Sorted order totals: [5, 10, 20, 30, 500] -> median = 20.0, Q25 = 10.0, Q75 = 30.0
    assert kpis.median_order_value == pytest.approx(20.0)
    assert kpis.order_value_iqr == pytest.approx(20.0)
    assert kpis.guest_revenue == pytest.approx(10.0)
    assert kpis.guest_revenue_pct == pytest.approx(100.0 * 10.0 / 565.0)
    assert kpis.guest_order_count == 1
    assert kpis.cancelled_value_share_pct == pytest.approx(100.0 * 113.0 / 678.0)
    assert kpis.cancelled_invoice_count == 2
    assert kpis.partial_months_present == ("2011-12",)


def test_monthly_trends_consecutive_complete_months_gap_and_partial_exclusion() -> None:
    tx = _make_tx_df()
    monthly = compute_monthly_trends(tx).set_index("invoice_month")

    # 2011-01: first month -> NaN MoM & NaN 3M avg
    assert pd.isna(monthly.loc["2011-01", "mom_growth_pct"])
    assert pd.isna(monthly.loc["2011-01", "rolling_3m_avg_revenue"])

    # 2011-02: consecutive after Jan (+50%), only 2 complete months -> NaN 3M avg
    assert monthly.loc["2011-02", "mom_growth_pct"] == pytest.approx(50.0)
    assert pd.isna(monthly.loc["2011-02", "rolling_3m_avg_revenue"])

    # 2011-03: 3 consecutive complete months (20 + 30 + 510) / 3 = 186.6667
    assert monthly.loc["2011-03", "revenue"] == pytest.approx(510.0)
    assert monthly.loc["2011-03", "mom_growth_pct"] == pytest.approx(1600.0)
    assert monthly.loc["2011-03", "rolling_3m_avg_revenue"] == pytest.approx((20.0 + 30.0 + 510.0) / 3.0)

    # 2011-12 partial: must be NaN for prev, MoM, and 3M avg
    assert pd.isna(monthly.loc["2011-12", "prev_complete_month_revenue"])
    assert pd.isna(monthly.loc["2011-12", "mom_growth_pct"])
    assert pd.isna(monthly.loc["2011-12", "rolling_3m_avg_revenue"])

    # Peak/trough excludes partial 2011-12 (revenue 5.0)
    peak, trough = get_peak_and_trough_complete_months(monthly.reset_index())
    assert peak is not None and peak["invoice_month"] == "2011-03"
    assert trough is not None and trough["invoice_month"] == "2011-01"

    # Calendar gap test: Jan, Feb, (gap Mar), Apr, May, Jun
    gap_df = pd.DataFrame(
        [
            ("G1", "S1", "A", "C1", "UK", "2011-01-05 10:00:00", "2011-01", 2, 10, 1, 100.0, 100.0, 0, 0, 0),
            ("G2", "S1", "A", "C1", "UK", "2011-02-05 10:00:00", "2011-02", 5, 10, 1, 120.0, 120.0, 0, 0, 0),
            ("G3", "S1", "A", "C1", "UK", "2011-04-05 10:00:00", "2011-04", 1, 10, 1, 150.0, 150.0, 0, 0, 0),
            ("G4", "S1", "A", "C1", "UK", "2011-05-05 10:00:00", "2011-05", 3, 10, 1, 180.0, 180.0, 0, 0, 0),
            ("G5", "S1", "A", "C1", "UK", "2011-06-05 10:00:00", "2011-06", 6, 10, 1, 210.0, 210.0, 0, 0, 0),
        ],
        columns=tx.columns,
    )
    gm = compute_monthly_trends(gap_df).set_index("invoice_month")
    assert pd.isna(gm.loc["2011-04", "mom_growth_pct"])
    assert pd.isna(gm.loc["2011-04", "rolling_3m_avg_revenue"])
    assert gm.loc["2011-05", "mom_growth_pct"] == pytest.approx(20.0)
    assert pd.isna(gm.loc["2011-05", "rolling_3m_avg_revenue"])
    assert gm.loc["2011-06", "rolling_3m_avg_revenue"] == pytest.approx((150.0 + 180.0 + 210.0) / 3.0)


def test_country_and_uk_vs_international_reconcile() -> None:
    tx = _make_tx_df()
    country_df = compute_country_performance(tx)
    assert country_df["revenue_share_pct"].sum() == pytest.approx(100.0)
    assert country_df.iloc[0]["country"] == "France"
    assert country_df.iloc[0]["revenue"] == pytest.approx(510.0)

    split = compute_uk_vs_international(tx)
    assert split["revenue"].sum() == pytest.approx(565.0)
    assert split["revenue_share_pct"].sum() == pytest.approx(100.0)


def test_pareto_abc_computed_over_full_population_not_min_orders_display_filter() -> None:
    tx = _make_tx_df()
    # SKU_B alone is 500/565 = 88.5% -> must STILL be Class A (crossing 80%)
    prod = compute_product_performance(tx).set_index("stock_code")
    assert prod.loc["SKU_B", "abc_class"] == "A"
    assert prod.loc["SKU_A", "abc_class"] == "B"  # prev_cum 88.5% < 95%
    assert prod.loc["SKU_C", "abc_class"] == "C"  # prev_cum 98.2% >= 95%
    assert prod["revenue_share_pct"].sum() == pytest.approx(100.0)

    # Quantity-weighted average realized price for SKU_A: (20+30+5)/(2+3+1) = 55/6
    assert prod.loc["SKU_A", "avg_realized_price"] == pytest.approx(55.0 / 6.0)

    # Applying min_orders=2 display filter keeps SKU_A ONLY without changing its ABC class or share
    top_df, bottom_df = get_top_and_bottom_products(prod.reset_index(), n=5, sort_by="revenue", min_orders=2)
    assert top_df["stock_code"].tolist() == ["SKU_A"]
    assert bottom_df["stock_code"].tolist() == ["SKU_A"]
    assert top_df.iloc[0]["abc_class"] == prod.loc["SKU_A", "abc_class"]
    assert top_df.iloc[0]["revenue_share_pct"] == pytest.approx(prod.loc["SKU_A", "revenue_share_pct"])


def test_demand_heatmap_counts_distinct_invoices_per_slot_for_multislot_invoice() -> None:
    # Single invoice spanning Monday 10:59 and Monday 11:01
    multi_slot_tx = pd.DataFrame(
        [
            ("INV_SPLIT", "S1", "A", "C1", "UK", "2011-11-07 10:59:00", "2011-11", 0, 10, 1, 5.0, 5.0, 0, 0, 0),
            ("INV_SPLIT", "S2", "B", "C1", "UK", "2011-11-07 11:01:00", "2011-11", 0, 11, 2, 5.0, 10.0, 0, 0, 0),
            ("INV_SPLIT", "S3", "C", "C1", "UK", "2011-11-07 10:59:30", "2011-11", 0, 10, 1, 5.0, 5.0, 0, 0, 0),
        ],
        columns=_make_tx_df().columns,
    )
    kpis = compute_executive_kpis(multi_slot_tx)
    heatmap = compute_demand_heatmap(multi_slot_tx)

    assert heatmap.shape == (7, 24)
    assert kpis.total_orders == 1
    assert int(heatmap.loc[0, 10]) == 1  # two lines same slot -> counted once
    assert int(heatmap.loc[0, 11]) == 1  # same invoice in next hour -> counted once
    assert int(heatmap.to_numpy().sum()) == 2  # intentionally > total_orders (1)


def test_exclusion_audit_separates_cancellations_from_negative_adjustments() -> None:
    excl = pd.DataFrame(
        [
            ("C100", "S1", "ITEM 1", -2, 5.0, 10.0, "cancelled_invoice"),
            ("C100", "S2", "ITEM 2", -1, 15.0, 15.0, "cancelled_invoice"),
            ("C101", "S1", "ITEM 1", -4, 5.0, 20.0, "cancelled_invoice"),
            ("999", "S1", "DAMAGED", -50, 0.0, 0.0, "negative_quantity_adjustment"),
        ],
        columns=[
            "invoice_no",
            "stock_code",
            "description",
            "quantity",
            "unit_price",
            "abs_line_value",
            "exclusion_reason",
        ],
    )
    audit = compute_exclusion_audit_summary(excl, valid_revenue=45.0)
    assert audit["cancelled_row_count"] == 3
    assert audit["cancelled_invoice_count"] == 2
    assert audit["cancelled_value"] == pytest.approx(45.0)
    assert audit["cancelled_value_share_pct"] == pytest.approx(50.0)
    assert audit["negative_adj_row_count"] == 1
    assert audit["negative_adj_units"] == 50
    assert audit["negative_adj_value"] == pytest.approx(0.0)

    top_cancel = compute_top_cancelled_skus(excl, top_n=5)
    assert top_cancel["stock_code"].tolist() == ["S1", "S2"]
    assert float(top_cancel.loc[0, "cancelled_value"]) == pytest.approx(30.0)


def test_metrics_empty_dataframe_safety_and_immutability() -> None:
    tx = _make_tx_df()
    before = tx.copy(deep=True)
    compute_executive_kpis(tx)
    compute_monthly_trends(tx)
    compute_country_performance(tx)
    compute_product_performance(tx)
    compute_demand_heatmap(tx)
    pd.testing.assert_frame_equal(tx, before, check_dtype=True, check_exact=True)

    empty = tx.iloc[0:0].copy()
    assert compute_executive_kpis(empty).total_orders == 0
    assert compute_monthly_trends(empty).empty
    assert compute_country_performance(empty).empty
    assert compute_product_performance(empty).empty
    assert compute_demand_heatmap(empty).shape == (7, 24)
    assert int(compute_demand_heatmap(empty).to_numpy().sum()) == 0
