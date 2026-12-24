"""Unit tests for deterministic, tie-safe RFM scoring, 6-segment coverage, and repeat analysis."""

from __future__ import annotations

import itertools

import pandas as pd
import pytest

from config import RFM_SEGMENT_ORDER
from src.analytics.rfm import (
    assign_rfm_segment,
    assign_rfm_segments,
    compute_order_frequency_distribution,
    compute_rfm_analysis,
    score_frequency,
    score_monetary,
    score_recency,
)


def _rfm_tx_fixture() -> pd.DataFrame:
    rows = [
        # C1: very recent (2011-12-09 -> R=1d), 8 orders (F=5), high spend
        *[
            (f"I1_{i}", "S1", "A", "C1", "UK", f"2011-12-0{i+1} 10:00:00", "2011-12", 1, 10, 1, 100.1234, 100.1234, 0, 0, 1)
            for i in range(8)
        ],
        # C2 & C3: exact recency tie (2011-11-20) and exact monetary tie (50.0)
        ("I2_1", "S1", "A", "C2", "UK", "2011-11-20 09:00:00", "2011-11", 6, 9, 1, 50.0, 50.0, 0, 0, 0),
        ("I2_2", "S1", "A", "C2", "UK", "2011-11-20 15:00:00", "2011-11", 6, 15, 1, 50.0, 50.0, 0, 0, 0),
        ("I3_1", "S1", "A", "C3", "UK", "2011-11-20 11:00:00", "2011-11", 6, 11, 2, 50.0, 100.0, 0, 0, 0),
        # C4: old one-time buyer (2011-01-10)
        ("I4_1", "S1", "A", "C4", "France", "2011-01-10 10:00:00", "2011-01", 0, 10, 1, 20.0, 20.0, 0, 0, 0),
        # Guest row (must be excluded from RFM and reported!)
        ("IG_1", "S1", "A", None, "UK", "2011-12-09 12:00:00", "2011-12", 4, 12, 1, 75.5, 75.5, 1, 0, 1),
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


def test_exhaustive_125_rfm_tuples_mutually_exclusive_and_parity() -> None:
    tuples = list(itertools.product(range(1, 6), repeat=3))
    assert len(tuples) == 125

    df = pd.DataFrame(tuples, columns=["r_score", "f_score", "m_score"])
    vec_segments = assign_rfm_segments(df).tolist()
    scalar_segments = [assign_rfm_segment(r, f, m) for r, f, m in tuples]

    assert vec_segments == scalar_segments
    assert all(seg in RFM_SEGMENT_ORDER for seg in vec_segments)
    assert set(vec_segments) == set(RFM_SEGMENT_ORDER)


def test_frequency_bin_boundaries() -> None:
    freq = pd.Series([1, 2, 3, 4, 5, 7, 8, 20])
    assert score_frequency(freq).tolist() == [1, 2, 3, 3, 4, 4, 5, 5]


def test_rfm_snapshot_guest_exclusion_precision_and_tie_fairness() -> None:
    tx = _rfm_tx_fixture()
    res = compute_rfm_analysis(tx)

    assert res.snapshot_date == "2011-12-09"
    assert res.identified_customer_count == 4
    assert res.excluded_guest_rows == 1
    assert res.excluded_guest_revenue == pytest.approx(75.5)

    rfm = res.rfm_table.set_index("customer_id")
    # C1 last purchase 2011-12-08 -> snapshot 2011-12-09 -> recency = 1 day
    assert int(rfm.loc["C1", "recency_days"]) == 1
    assert int(rfm.loc["C1", "frequency_orders"]) == 8
    assert int(rfm.loc["C1", "f_score"]) == 5
    # Full monetary precision preserved (8 * 100.1234 = 800.9872)
    assert rfm.loc["C1", "monetary_value"] == pytest.approx(800.9872, abs=1e-9)

    # C2 and C3 share identical recency_days and identical monetary_value -> identical R and M scores!
    assert int(rfm.loc["C2", "recency_days"]) == int(rfm.loc["C3", "recency_days"])
    assert int(rfm.loc["C2", "r_score"]) == int(rfm.loc["C3", "r_score"])
    assert rfm.loc["C2", "monetary_value"] == pytest.approx(rfm.loc["C3", "monetary_value"])
    assert int(rfm.loc["C2", "m_score"]) == int(rfm.loc["C3", "m_score"])

    # Segment summary & repeat vs one-time reconcile exactly with full float precision
    ident_rev = float(tx.loc[tx["is_guest"] == 0, "line_revenue"].sum())
    assert res.segment_summary["customer_count"].sum() == 4
    assert res.segment_summary["total_historical_revenue"].sum() == pytest.approx(ident_rev, abs=1e-9)
    assert list(res.segment_summary["segment"]) == list(RFM_SEGMENT_ORDER)

    rv = res.repeat_vs_onetime.set_index("customer_type")
    assert int(rv.loc["Repeat Customers", "customer_count"]) == 2  # C1, C2
    assert int(rv.loc["One-Time Customers", "customer_count"]) == 2  # C3, C4
    assert rv["total_historical_revenue"].sum() == pytest.approx(ident_rev, abs=1e-9)
    assert rv["total_orders"].sum() == 12

    dist = compute_order_frequency_distribution(res.rfm_table)
    assert int(dist["customer_count"].sum()) == 4


def test_rfm_row_order_invariance() -> None:
    tx = _rfm_tx_fixture()
    res_orig = compute_rfm_analysis(tx)
    res_shuf = compute_rfm_analysis(tx.sample(frac=1.0, random_state=42).reset_index(drop=True))
    pd.testing.assert_frame_equal(res_orig.rfm_table, res_shuf.rfm_table, check_dtype=True, check_exact=True)
    pd.testing.assert_frame_equal(
        res_orig.segment_summary, res_shuf.segment_summary, check_dtype=True, check_exact=True
    )


def test_rfm_single_customer_empty_safety_and_immutability() -> None:
    tx = _rfm_tx_fixture()
    before = tx.copy(deep=True)
    compute_rfm_analysis(tx)
    pd.testing.assert_frame_equal(tx, before, check_dtype=True, check_exact=True)

    single = tx.loc[tx["customer_id"] == "C4"].copy()
    res_single = compute_rfm_analysis(single)
    assert res_single.identified_customer_count == 1
    assert int(res_single.rfm_table.iloc[0]["r_score"]) in range(1, 6)
    assert int(res_single.rfm_table.iloc[0]["f_score"]) == 1
    assert int(res_single.rfm_table.iloc[0]["m_score"]) in range(1, 6)

    empty_res = compute_rfm_analysis(tx.iloc[0:0].copy())
    assert empty_res.identified_customer_count == 0
    assert empty_res.rfm_table.empty
    assert len(empty_res.segment_summary) == 6
    assert score_recency(pd.Series(dtype="int64")).empty
    assert score_monetary(pd.Series(dtype="float64")).empty
