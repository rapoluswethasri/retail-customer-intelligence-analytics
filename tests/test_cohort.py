"""Unit tests and real UCI SQL-vs-Python parity test for cohort retention analytics."""

from __future__ import annotations

import pandas as pd
import pytest

from config import ANALYTICAL_QUERIES_PATH, DB_PATH
from src.analytics import cohort, rfm
from src.db import connection, repository


def _tx_row(
    inv: str,
    cust: str | None,
    inv_date: str,
    rev: float,
    is_partial: int = 0,
    is_non_product: int = 0,
) -> tuple:
    is_guest = 1 if cust is None else 0
    return (
        inv,
        "S1",
        "ITEM",
        cust,
        "United Kingdom",
        inv_date,
        inv_date[:7],
        0,
        10,
        1,
        rev,
        rev,
        is_guest,
        is_non_product,
        is_partial,
    )


_TX_COLS = [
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
]


def _make_df(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=_TX_COLS)


def test_year_boundary_rollover_future_nan_and_zero_activity_elapsed() -> None:
    # Full window 2010-12-01 .. 2011-03-31 (all complete)
    # C1 acquired 2010-12, returns 2011-01 (index 1) and 2011-03 (index 3); NO activity in 2011-02 (index 2 -> 0, not NaN!)
    # C2 acquired 2011-01, no return -> 2011-01 index 2 (2011-03) = 0, index 3 (2011-04 future) = NaN!
    df = _make_df(
        [
            _tx_row("I1", "C1", "2010-12-10 10:00:00", 50.0),
            _tx_row("I2", "C1", "2011-01-12 10:00:00", 30.0),
            _tx_row("I3", "C1", "2011-03-15 10:00:00", 40.0),
            _tx_row("I4", "C2", "2011-01-05 10:00:00", 20.0),
            # Guest row excluded
            _tx_row("IG", None, "2011-01-08 10:00:00", 99.0),
        ]
    )
    res = cohort.compute_cohort_analysis(
        df,
        start_date="2010-12-01",
        end_date="2011-03-31",
        dataset_min_date="2010-12-01",
        dataset_max_date="2011-03-31",
    )
    assert res.excluded_guest_rows == 1
    assert res.excluded_guest_revenue == pytest.approx(99.0)
    assert res.partial_months == frozenset()
    assert not res.is_window_truncated

    ret = res.retention_pct_matrix
    assert ret.loc["2010-12", 0] == pytest.approx(100.0)
    assert ret.loc["2010-12", 1] == pytest.approx(100.0)
    assert ret.loc["2010-12", 2] == pytest.approx(0.0)   # elapsed zero-activity
    assert ret.loc["2010-12", 3] == pytest.approx(100.0)
    assert ret.loc["2011-01", 0] == pytest.approx(100.0)
    assert ret.loc["2011-01", 2] == pytest.approx(0.0)   # elapsed zero-activity
    assert pd.isna(ret.loc["2011-01", 3])                # future month 2011-04 -> NaN!

    # Average Observed Revenue per Active Customer at (2010-12, 2) is NaN (0 active)
    assert pd.isna(res.avg_observed_rev_matrix.loc["2010-12", 2])
    assert res.avg_observed_rev_matrix.loc["2010-12", 1] == pytest.approx(30.0)


def test_dataset_beginning_mid_month_flags_partial_cohort_and_excludes_from_kpis() -> None:
    # Dataset begins mid-month: 2010-12-15 .. 2011-03-31, selected full window 2010-12-01 .. 2011-03-31
    df = _make_df(
        [
            _tx_row("I1", "C1", "2010-12-15 10:00:00", 50.0),
            _tx_row("I2", "C1", "2011-01-10 10:00:00", 50.0),  # 100% M1 for partial 2010-12!
            _tx_row("I3", "C2", "2011-01-05 10:00:00", 25.0),
            _tx_row("I4", "C3", "2011-01-06 10:00:00", 25.0),
            _tx_row("I5", "C2", "2011-02-05 10:00:00", 25.0),  # 50% M1 for complete 2011-01
            _tx_row("I6", "C4", "2011-02-08 10:00:00", 25.0),
            _tx_row("I7", "C4", "2011-03-08 10:00:00", 25.0),  # 100% M1? Only if C4 alone -> 1/1
        ]
    )
    res = cohort.compute_cohort_analysis(
        df,
        start_date="2010-12-01",
        end_date="2011-03-31",
        dataset_min_date="2010-12-15",
        dataset_max_date="2011-03-31",
    )
    assert "2010-12" in res.partial_months
    assert "dataset_start" in res.partial_month_reasons["2010-12"]
    assert bool(res.partial_cell_mask.loc["2010-12", 0]) is True
    assert bool(res.partial_cell_mask.loc["2010-12", 1]) is True

    # E_1 must exclude partial 2010-12 cohort! Only 2011-01 (1/2) and 2011-02 (1/1) are eligible
    k = res.summary_kpis
    assert k["m1_eligible_cohort_count"] == 2
    assert k["m1_eligible_active"] == 2
    assert k["m1_eligible_cohort_size_sum"] == 3
    assert k["m1_weighted_retention_pct"] == pytest.approx(200.0 / 3.0)
    assert k["best_m1_complete_cohort"] == "2011-02"
    # Avg complete cohort size excludes 2010-12 (size 1); mean of [2, 1] = 1.5
    assert k["avg_complete_cohort_size"] == pytest.approx(1.5)


def test_dataset_ending_mid_month_flags_entire_diagonal_and_excludes_from_kpis() -> None:
    df = _make_df(
        [
            _tx_row("I1", "C1", "2011-01-05 10:00:00", 10.0),
            _tx_row("I2", "C1", "2011-02-05 10:00:00", 10.0),
            _tx_row("I3", "C1", "2011-04-05 10:00:00", 10.0, is_partial=1),  # M3 hits partial 2011-04
            _tx_row("I4", "C2", "2011-02-05 10:00:00", 10.0),
            _tx_row("I5", "C2", "2011-03-05 10:00:00", 10.0),
            _tx_row("I6", "C3", "2011-03-05 10:00:00", 10.0),
            _tx_row("I7", "C3", "2011-04-05 10:00:00", 10.0, is_partial=1),  # M1 hits partial 2011-04
        ]
    )
    res = cohort.compute_cohort_analysis(
        df,
        start_date="2011-01-01",
        end_date="2011-04-12",
        dataset_min_date="2011-01-01",
        dataset_max_date="2011-04-12",
    )
    assert "2011-04" in res.partial_months
    assert "dataset_end" in res.partial_month_reasons["2011-04"]
    assert bool(res.partial_cell_mask.loc["2011-01", 3]) is True
    assert bool(res.partial_cell_mask.loc["2011-02", 2]) is True
    assert bool(res.partial_cell_mask.loc["2011-03", 1]) is True
    # 2011-01 M3 hits partial 2011-04 -> 0 eligible complete cohorts at M3!
    assert res.summary_kpis["m3_eligible_cohort_count"] == 0
    assert res.summary_kpis["m3_weighted_retention_pct"] is None
    # E_1 has 2011-01 (1/1) and 2011-02 (1/1), excluding 2011-03 (M1 hits partial 2011-04)
    assert res.summary_kpis["m1_eligible_cohort_count"] == 2
    assert res.summary_kpis["m1_weighted_retention_pct"] == pytest.approx(100.0)


def test_multimonth_selected_window_with_partial_first_and_last_months() -> None:
    # Full dataset is complete Jan..Jun, user filters Feb 15 .. May 20
    df = _make_df(
        [
            _tx_row("I1", "C1", "2011-02-16 10:00:00", 10.0),
            _tx_row("I2", "C1", "2011-03-10 10:00:00", 10.0),
            _tx_row("I3", "C2", "2011-03-05 10:00:00", 10.0),
            _tx_row("I4", "C3", "2011-03-06 10:00:00", 10.0),
            _tx_row("I5", "C2", "2011-04-05 10:00:00", 10.0),
            _tx_row("I6", "C4", "2011-04-06 10:00:00", 10.0),
            _tx_row("I7", "C4", "2011-05-10 10:00:00", 10.0),
        ]
    )
    res = cohort.compute_cohort_analysis(
        df,
        start_date="2011-02-15",
        end_date="2011-05-20",
        dataset_min_date="2011-01-01",
        dataset_max_date="2011-06-30",
    )
    assert res.is_window_truncated is True
    assert res.partial_months == frozenset({"2011-02", "2011-05"})
    assert "window_start" in res.partial_month_reasons["2011-02"]
    assert "window_end" in res.partial_month_reasons["2011-05"]
    # Only 2011-03 (M1 -> 2011-04) is eligible at E_1!
    assert res.summary_kpis["m1_eligible_cohort_count"] == 1
    assert res.summary_kpis["m1_eligible_active"] == 1
    assert res.summary_kpis["m1_eligible_cohort_size_sum"] == 2
    assert res.summary_kpis["m1_weighted_retention_pct"] == pytest.approx(50.0)
    assert res.summary_kpis["best_m1_complete_cohort"] == "2011-03"


def test_complete_selected_window_over_inherently_incomplete_dataset_month() -> None:
    # Dataset ends 2011-12-09, user requests FULL calendar Oct..Dec (2011-10-01 .. 2011-12-31)
    df = _make_df(
        [
            _tx_row("I1", "C1", "2011-10-05 10:00:00", 10.0),
            _tx_row("I2", "C1", "2011-11-05 10:00:00", 10.0),
            _tx_row("I3", "C2", "2011-10-10 10:00:00", 10.0),
            _tx_row("I4", "C3", "2011-11-06 10:00:00", 10.0),
            _tx_row("I5", "C3", "2011-12-05 10:00:00", 10.0, is_partial=1),
            _tx_row("I6", "C4", "2011-12-08 10:00:00", 10.0, is_partial=1),
        ]
    )
    res = cohort.compute_cohort_analysis(
        df,
        start_date="2011-10-01",
        end_date="2011-12-31",
        dataset_min_date="2010-12-01",
        dataset_max_date="2011-12-09",
    )
    # 2011-12 MUST remain incomplete even though win_end is Dec 31!
    assert "2011-12" in res.partial_months
    assert "dataset_end" in res.partial_month_reasons["2011-12"]
    assert res.summary_kpis["m1_eligible_cohort_count"] == 1  # 2011-10 only (1/2)
    assert res.summary_kpis["m1_weighted_retention_pct"] == pytest.approx(50.0)
    assert res.summary_kpis["best_m1_complete_cohort"] == "2011-10"


def test_time_to_second_purchase_dedupes_lines_and_handles_same_day_repeat() -> None:
    df = _make_df(
        [
            # C1: multi-line first order spanning 09:00 and 10:00, second distinct order same day 15:00 -> 0 days!
            _tx_row("I1", "C1", "2011-01-10 09:00:00", 10.0),
            _tx_row("I1", "C1", "2011-01-10 10:00:00", 15.0),
            _tx_row("I2", "C1", "2011-01-10 15:00:00", 20.0),
            # C2: first order Jan 10, second order Jan 20 -> 10 days
            _tx_row("I3", "C2", "2011-01-10 08:00:00", 10.0),
            _tx_row("I4", "C2", "2011-01-20 12:00:00", 10.0),
            # C3: one-time buyer -> excluded from time_to_second_purchase
            _tx_row("I5", "C3", "2011-01-15 12:00:00", 10.0),
        ]
    )
    res = cohort.compute_cohort_analysis(
        df,
        start_date="2011-01-01",
        end_date="2011-01-31",
        dataset_min_date="2011-01-01",
        dataset_max_date="2011-01-31",
    )
    days = res.time_to_second_purchase_days
    assert int(days.loc["C1"]) == 0
    assert int(days.loc["C2"]) == 10
    assert "C3" not in days.index
    assert res.summary_kpis["same_day_repeat_count"] == 1
    assert res.summary_kpis["repeat_customers_count"] == 2
    assert res.summary_kpis["excluded_one_time_count"] == 1
    assert res.summary_kpis["median_days_to_second"] == pytest.approx(5.0)


def test_requires_dataset_bounds_when_non_empty_and_handles_empty_and_immutability() -> None:
    df = _make_df([_tx_row("I1", "C1", "2011-01-10 10:00:00", 10.0)])
    with pytest.raises(ValueError, match="dataset_min_date"):
        cohort.compute_cohort_analysis(df, start_date="2011-01-01", end_date="2011-01-31")

    before = df.copy(deep=True)
    res_single = cohort.compute_cohort_analysis(
        df,
        start_date="2011-01-01",
        end_date="2011-01-31",
        dataset_min_date="2011-01-01",
        dataset_max_date="2011-01-31",
    )
    pd.testing.assert_frame_equal(df, before, check_dtype=True, check_exact=True)
    assert res_single.summary_kpis["m1_weighted_retention_pct"] is None

    empty_res = cohort.compute_cohort_analysis(df.iloc[0:0].copy())
    assert empty_res.summary_kpis["total_cohorts"] == 0
    assert empty_res.active_customers_matrix.empty


def test_missing_intermediate_cohort_month_and_repeat_parity_with_rfm() -> None:
    # No new customers acquired in 2011-02 (gap cohort)
    df = _make_df(
        [
            _tx_row("I1", "C1", "2011-01-10 10:00:00", 10.0),
            _tx_row("I2", "C1", "2011-03-10 10:00:00", 10.0),
            _tx_row("I3", "C2", "2011-03-12 10:00:00", 10.0),
        ]
    )
    res = cohort.compute_cohort_analysis(
        df,
        start_date="2011-01-01",
        end_date="2011-03-31",
        dataset_min_date="2011-01-01",
        dataset_max_date="2011-03-31",
    )
    assert list(res.cohort_sizes.index) == ["2011-01", "2011-03"]
    assert res.retention_pct_matrix.loc["2011-01", 2] == pytest.approx(100.0)
    assert res.retention_pct_matrix.loc["2011-01", 1] == pytest.approx(0.0)

    rfm_res = rfm.compute_rfm_analysis(df)
    rv = rfm_res.repeat_vs_onetime.set_index("customer_type")
    assert int(res.cohort_repeat_breakdown["repeat_customers"].sum()) == int(rv.loc["Repeat Customers", "customer_count"])
    assert int(res.cohort_repeat_breakdown["one_time_customers"].sum()) == int(rv.loc["One-Time Customers", "customer_count"])


def test_real_uci_sql_cohort_retention_parity() -> None:
    if not repository.is_database_ready(DB_PATH):
        pytest.skip("Real UCI SQLite DB not initialized.")

    # Extract unmodified sql_cohort_retention query from sql/analytical_queries.sql
    raw_sql = ANALYTICAL_QUERIES_PATH.read_text(encoding="utf-8")
    marker = "-- @id: sql_cohort_retention"
    block = raw_sql.split(marker, 1)[1].split("-- @id:", 1)[0]
    sql_lines = [line for line in block.splitlines() if not line.strip().startswith("--")]
    cohort_sql = "\n".join(sql_lines).strip()

    with connection.managed_connection(DB_PATH, readonly=True) as conn:
        sql_df = pd.read_sql_query(cohort_sql, conn)

    opts = repository.get_filter_options(DB_PATH)
    tx_df = repository.load_transactions(DB_PATH, include_non_product=False)
    py_res = cohort.compute_cohort_analysis(
        tx_df,
        start_date=opts.min_date,
        end_date=opts.max_date,
        dataset_min_date=opts.min_date,
        dataset_max_date=opts.max_date,
    )

    merged = sql_df.merge(
        py_res.long_table,
        on=["cohort_month", "cohort_index"],
        how="left",
        suffixes=("_sql", "_py"),
    )
    assert len(merged) == len(sql_df)
    assert (merged["cohort_size_sql"] == merged["cohort_size_py"]).all()
    assert (merged["active_customers_sql"] == merged["active_customers_py"]).all()
    assert float((merged["retention_pct_sql"] - merged["retention_pct_py"]).abs().max()) <= 0.01
    assert float((merged["cohort_revenue_sql"] - merged["cohort_revenue_py"]).abs().max()) <= 0.01

    # Every Python cell omitted by sparse SQL must have active_customers == 0
    sql_keys = set(zip(sql_df["cohort_month"], sql_df["cohort_index"]))
    py_only = py_res.long_table.loc[
        ~py_res.long_table.apply(lambda r: (r["cohort_month"], r["cohort_index"]) in sql_keys, axis=1)
    ]
    assert (py_only["active_customers"] == 0).all()

    # Exact baseline reconciliation
    assert int(py_res.cohort_sizes.sum()) == 4334
    assert "2011-12" in py_res.partial_months
