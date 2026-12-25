"""Unit, boundary, edge-case, compliance, and real-UCI reconciliation tests for M8 insights."""

from __future__ import annotations

import math
import sys
from typing import Any

import numpy as np
import pandas as pd
import pytest

from config import (
    DB_PATH,
    DEFAULT_INSIGHT_THRESHOLDS,
    EXCLUSION_CANCELLATION_DISCLOSURE,
    HISTORICAL_REVENUE_DISCLOSURE,
)
from src.analytics import cohort, insights, metrics, rfm
from src.db import repository


def _base_kpis(**overrides: Any) -> metrics.ExecutiveKPIs:
    defaults: dict[str, Any] = {
        "total_revenue": 100_000.0,
        "total_orders": 200,
        "identified_customers": 100,
        "units_sold": 10_000,
        "mean_order_value": 500.0,
        "median_order_value": 300.0,
        "order_value_iqr": 250.0,
        "guest_revenue": 12_000.0,
        "guest_revenue_pct": 12.0,
        "guest_order_count": 20,
        "non_product_rows_present": 0,
        "cancelled_value_share_pct": 4.0,
        "cancelled_invoice_count": 10,
        "partial_months_present": ("2011-12",),
    }
    defaults.update(overrides)
    return metrics.ExecutiveKPIs(**defaults)


def _base_monthly(complete_revs: list[tuple[str, float]] | None = None, include_partial: bool = True) -> pd.DataFrame:
    if complete_revs is None:
        complete_revs = [
            ("2011-01", 10_000.0),
            ("2011-02", 12_000.0),
            ("2011-03", 24_000.0),
        ]
    rows: list[dict[str, Any]] = []
    prev_rev: float | None = None
    for ym, rev in complete_revs:
        mom = ((rev - prev_rev) / prev_rev * 100.0) if (prev_rev is not None and prev_rev > 0) else np.nan
        rows.append(
            {
                "invoice_month": ym,
                "revenue": rev,
                "orders": 50,
                "identified_customers": 30,
                "units_sold": 1_000,
                "avg_order_value": rev / 50.0,
                "guest_revenue_pct": 10.0,
                "is_partial_month": 0,
                "prev_complete_month_revenue": prev_rev if prev_rev is not None else np.nan,
                "mom_growth_pct": mom,
                "rolling_3m_avg_revenue": np.nan,
            }
        )
        prev_rev = rev
    if include_partial:
        rows.append(
            {
                "invoice_month": "2011-12",
                "revenue": 3_000.0,
                "orders": 10,
                "identified_customers": 8,
                "units_sold": 200,
                "avg_order_value": 300.0,
                "guest_revenue_pct": 10.0,
                "is_partial_month": 1,
                "prev_complete_month_revenue": np.nan,
                "mom_growth_pct": np.nan,
                "rolling_3m_avg_revenue": np.nan,
            }
        )
    return pd.DataFrame(rows)


def _base_countries(
    rows: list[tuple[str, float, int, float]] | None = None,
) -> pd.DataFrame:
    if rows is None:
        rows = [
            ("United Kingdom", 75_000.0, 150, 500.0),
            ("Netherlands", 25_000.0, 30, 833.33),
        ]
    total_rev = sum(r[1] for r in rows)
    out = []
    cum = 0.0
    for rank, (name, rev, orders, aov) in enumerate(rows, start=1):
        share = (100.0 * rev / total_rev) if total_rev > 0 else 0.0
        cum += share
        out.append(
            {
                "revenue_rank": rank,
                "country": name,
                "revenue": rev,
                "orders": orders,
                "identified_customers": max(1, orders // 2),
                "units_sold": orders * 10,
                "avg_order_value": aov,
                "revenue_share_pct": share,
                "cumulative_share_pct": cum,
                "is_uk": name == "United Kingdom",
            }
        )
    return pd.DataFrame(out)


def _base_products(
    n_skus: int = 30,
    top10_share_pct: float = 40.0,
    class_c_count: int = 16,
    single_order_count: int = 3,
) -> pd.DataFrame:
    # Ensure top_each >= rem_each using exact integer-friendly amounts
    top_k = min(10, n_skus)
    rem_n = n_skus - top_k
    total_rev = float(top_k * rem_n * 100) if rem_n > 0 else float(top_k * 100)
    top_total = total_rev * (top10_share_pct / 100.0)
    top_each = top_total / top_k
    rem_each = (total_rev - top_total) / rem_n if rem_n > 0 else 0.0

    rows = []
    cum = 0.0
    for i in range(n_skus):
        rev = top_each if i < top_k else rem_each
        share = 100.0 * rev / total_rev
        cum += share
        if i >= n_skus - class_c_count:
            abc = "C"
        elif i < 5:
            abc = "A"
        else:
            abc = "B"
        orders = 1 if i >= n_skus - single_order_count else 10
        rows.append(
            {
                "stock_code": f"SKU{i:03d}",
                "description": f"Product {i}",
                "is_non_product": 0,
                "units_sold": 100,
                "revenue": rev,
                "orders": orders,
                "identified_customers": 5,
                "avg_realized_price": rev / 100.0,
                "revenue_share_pct": share,
                "cumulative_revenue_pct": cum,
                "abc_class": abc,
            }
        )
    return pd.DataFrame(rows)


def _base_heatmap(zero_saturday: bool = True) -> pd.DataFrame:
    df = pd.DataFrame(1, index=list(range(7)), columns=list(range(24)), dtype="int64")
    df.index.name = "day_of_week"
    df.columns.name = "hour_of_day"
    if zero_saturday:
        df.loc[5, :] = 0
    df.loc[2, 12] = 120
    df.loc[3, 12] = 95
    return df


def _base_rfm(
    n_cust: int = 40,
    top10_share_pct: float = 50.0,
    at_risk_rev_pct: float = 15.0,
    repeat_cust_pct: float = 60.0,
    repeat_rev_pct: float = 85.0,
) -> rfm.RFMResult:
    top10_n = max(1, int(n_cust * 0.10))
    rem_n = n_cust - top10_n
    # Use exact integer-friendly amounts so sums avoid IEEE-754 drift (e.g. 50.0% == 50.0)
    if rem_n > 0 and top10_share_pct == 50.0:
        rem_each = 1_000.0
        top_each = (rem_n * rem_each) / top10_n
        total_rev = top10_n * top_each + rem_n * rem_each
    else:
        total_rev = 100_000.0
        top_each = (total_rev * top10_share_pct / 100.0) / top10_n
        rem_each = (total_rev * (100.0 - top10_share_pct) / 100.0) / rem_n if rem_n > 0 else 0.0

    rfm_rows = []
    for i in range(n_cust):
        rfm_rows.append(
            {
                "customer_id": f"C{i:04d}",
                "snapshot_date": "2011-12-10",
                "recency_days": 10 + i,
                "frequency_orders": 5 if i < int(n_cust * repeat_cust_pct / 100.0) else 1,
                "monetary_value": top_each if i < top10_n else rem_each,
                "r_score": 5 if i < top10_n else 3,
                "f_score": 5 if i < top10_n else 2,
                "m_score": 5 if i < top10_n else 3,
                "rfm_code": "555" if i < top10_n else "323",
                "segment": "Champions" if i < top10_n else "At Risk",
                "is_repeat_customer": 1 if i < int(n_cust * repeat_cust_pct / 100.0) else 0,
            }
        )
    seg_df = pd.DataFrame(
        [
            {"segment": "Champions", "customer_count": top10_n, "customer_share_pct": 100.0 * top10_n / n_cust, "total_historical_revenue": total_rev * 0.50, "revenue_share_pct": 50.0},
            {"segment": "Loyal Customers", "customer_count": 4, "customer_share_pct": 10.0, "total_historical_revenue": total_rev * 0.15, "revenue_share_pct": 15.0},
            {"segment": "Potential Loyalists", "customer_count": 4, "customer_share_pct": 10.0, "total_historical_revenue": total_rev * 0.10, "revenue_share_pct": 10.0},
            {"segment": "New Customers", "customer_count": 4, "customer_share_pct": 10.0, "total_historical_revenue": total_rev * 0.05, "revenue_share_pct": 5.0},
            {"segment": "At Risk", "customer_count": 10, "customer_share_pct": 25.0, "total_historical_revenue": total_rev * at_risk_rev_pct / 100.0, "revenue_share_pct": at_risk_rev_pct},
            {"segment": "Lost Customers", "customer_count": max(0, n_cust - top10_n - 22), "customer_share_pct": 35.0, "total_historical_revenue": total_rev * max(0.0, 20.0 - at_risk_rev_pct) / 100.0, "revenue_share_pct": max(0.0, 20.0 - at_risk_rev_pct)},
        ]
    )
    rep_cnt = int(round(n_cust * repeat_cust_pct / 100.0))
    one_cnt = n_cust - rep_cnt
    repeat_df = pd.DataFrame(
        [
            {"customer_type": "Repeat Customers", "customer_count": rep_cnt, "customer_share_pct": repeat_cust_pct, "revenue_share_pct": repeat_rev_pct},
            {"customer_type": "One-Time Customers", "customer_count": one_cnt, "customer_share_pct": 100.0 - repeat_cust_pct, "revenue_share_pct": 100.0 - repeat_rev_pct},
        ]
    )
    return rfm.RFMResult(
        rfm_table=pd.DataFrame(rfm_rows),
        segment_summary=seg_df,
        repeat_vs_onetime=repeat_df,
        snapshot_date="2011-12-10",
        identified_customer_count=n_cust,
        excluded_guest_rows=10,
        excluded_guest_revenue=500.0,
    )


def _base_cohort(
    m1_pct: float | None = 22.0,
    m1_eligible: int = 5,
    repeat_cnt: int = 20,
    median_days: float | None = 45.0,
    is_truncated: bool = False,
    partial_months: frozenset[str] = frozenset({"2011-12"}),
) -> cohort.CohortAnalysisResult:
    empty = pd.DataFrame()
    return cohort.CohortAnalysisResult(
        active_customers_matrix=empty,
        retention_pct_matrix=empty,
        revenue_matrix=empty,
        avg_observed_rev_matrix=empty,
        partial_cell_mask=empty,
        cohort_sizes=pd.Series(dtype="int64"),
        weighted_retention_curve=empty,
        cohort_repeat_breakdown=empty,
        time_to_second_purchase_days=pd.Series(dtype="int64"),
        long_table=empty,
        partial_months=partial_months,
        partial_month_reasons={},
        is_window_truncated=is_truncated,
        summary_kpis={
            "m1_weighted_retention_pct": m1_pct,
            "m1_eligible_cohort_count": m1_eligible,
            "m1_eligible_active": 44,
            "m1_eligible_cohort_size_sum": 200,
            "m3_weighted_retention_pct": 26.0,
            "m3_eligible_cohort_count": 3,
            "best_m1_complete_cohort": "2011-01",
            "best_m1_complete_retention_pct": 35.0,
            "repeat_customers_count": repeat_cnt,
            "excluded_one_time_count": 15,
            "median_days_to_second": median_days,
            "mean_days_to_second": 60.0 if median_days is not None else None,
            "p75_days_to_second": 90.0 if median_days is not None else None,
            "same_day_repeat_count": 2,
        },
        excluded_guest_rows=10,
        excluded_guest_revenue=500.0,
    )


def _base_audit(cancelled_invoices: int = 10, cancelled_value: float = 4_000.0) -> dict[str, Any]:
    return {
        "cancelled_row_count": 20,
        "cancelled_invoice_count": cancelled_invoices,
        "cancelled_units": 100,
        "cancelled_value": cancelled_value,
        "cancelled_value_share_pct": 4.0,
        "negative_adj_row_count": 5,
        "negative_adj_units": 50,
        "negative_adj_value": 0.0,
    }


def _base_cancelled_skus(top1_val: float = 1_500.0, top2_val: float = 500.0) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"stock_code": "SKU_A", "description": "A", "cancelled_invoices": 1, "cancelled_lines": 1, "cancelled_units": 10, "cancelled_value": top1_val},
            {"stock_code": "SKU_B", "description": "B", "cancelled_invoices": 2, "cancelled_lines": 2, "cancelled_units": 5, "cancelled_value": top2_val},
            {"stock_code": "SKU_C", "description": "C", "cancelled_invoices": 50, "cancelled_lines": 50, "cancelled_units": 50, "cancelled_value": 400.0},
        ]
    )


def _run_default(**overrides: Any) -> insights.InsightReport:
    monthly = overrides.pop("monthly_df", _base_monthly())
    kwargs: dict[str, Any] = {
        "kpis": _base_kpis(),
        "monthly_df": monthly,
        "peak_month": {"invoice_month": "2011-03", "revenue": 24_000.0},
        "trough_month": {"invoice_month": "2011-01", "revenue": 10_000.0},
        "country_df": _base_countries(),
        "products_df": _base_products(),
        "demand_heatmap": _base_heatmap(),
        "exclusion_audit": _base_audit(),
        "top_cancelled_skus": _base_cancelled_skus(),
        "rfm_res": _base_rfm(),
        "cohort_res": _base_cohort(),
        "include_non_product": False,
        "thresholds": None,
    }
    kwargs.update(overrides)
    return insights.evaluate_business_insights(**kwargs)


def _by_id(report: insights.InsightReport) -> dict[str, insights.InsightItem]:
    return {item.rule_id: item for item in report.items}


# ---------------------------------------------------------------------------
# Contract, Purity, Thresholds & Compliance
# ---------------------------------------------------------------------------
def test_insights_module_is_pure_python_and_contract_strict() -> None:
    import subprocess
    from pathlib import Path

    src = Path(insights.__file__).read_text(encoding="utf-8")
    assert "import streamlit" not in src
    assert "from streamlit" not in src
    proc = subprocess.run(
        [sys.executable, "-c", "import sys, src.analytics.insights; assert 'streamlit' not in sys.modules"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    assert len(DEFAULT_INSIGHT_THRESHOLDS) == 7
    assert set(insights.ADJUSTABLE_THRESHOLD_BOUNDS.keys()) == set(DEFAULT_INSIGHT_THRESHOLDS.keys())
    assert set(insights.ADJUSTABLE_THRESHOLD_LABELS.keys()) == set(DEFAULT_INSIGHT_THRESHOLDS.keys())
    assert insights.VALID_INSIGHT_STATUSES == ("Warning", "Info", "Healthy", "Skipped")

    # is_positive=True allowed ONLY on status='Info'
    with pytest.raises(ValueError, match="is_positive"):
        insights.InsightItem(
            rule_id="TEST",
            title="Test",
            category="Market & Revenue",
            status="Healthy",
            is_positive=True,
            headline="h",
            observed_fact="f",
            recommended_action="a",
            reason="r",
            owner="o",
            kpi_to_track="k",
            formula="x",
            observed_value=1.0,
            threshold_value=None,
            threshold_key=None,
            unit="%",
        )


def test_normalize_thresholds_rejects_unknown_nan_bool_and_out_of_bounds() -> None:
    assert len(insights.normalize_thresholds(None)) == 7
    with pytest.raises(ValueError, match="Unsupported insight threshold"):
        insights.normalize_thresholds({"FIXED_AOV_SKEW_RATIO": 2.0})
    with pytest.raises(ValueError, match="finite numeric"):
        insights.normalize_thresholds({"country_concentration_pct": float("nan")})
    with pytest.raises(ValueError, match="finite numeric"):
        insights.normalize_thresholds({"country_concentration_pct": True})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="must be within"):
        insights.normalize_thresholds({"cancellation_rate_warning_pct": 99.0})
    with pytest.raises(ValueError, match="finite numeric"):
        insights.normalize_thresholds({"country_concentration_pct": float("inf")})
    with pytest.raises(ValueError, match="finite numeric"):
        insights.normalize_thresholds({"country_concentration_pct": float("-inf")})
    with pytest.raises(ValueError, match="finite numeric"):
        insights.normalize_thresholds({"country_concentration_pct": None})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="must be within"):
        insights.normalize_thresholds({"country_concentration_pct": 5.0})
    with pytest.raises(ValueError, match="must be within"):
        insights.normalize_thresholds({"country_concentration_pct": 100.1})

    # Exact min/max allowed bounds succeed for all 7 adjustable keys
    min_ov = {k: lo for k, (lo, _hi) in insights.ADJUSTABLE_THRESHOLD_BOUNDS.items()}
    max_ov = {k: hi for k, (_lo, hi) in insights.ADJUSTABLE_THRESHOLD_BOUNDS.items()}
    assert insights.normalize_thresholds(min_ov) == min_ov
    assert insights.normalize_thresholds(max_ov) == max_ov
    # Numeric string passes float coercion cleanly if within bounds
    assert insights.normalize_thresholds({"country_concentration_pct": "75.5"})["country_concentration_pct"] == 75.5


def test_all_16_rules_statuses_wording_and_report_helpers() -> None:
    report = _run_default()
    items = _by_id(report)

    assert len(report.items) == 16
    assert sum(report.status_counts.values()) == 16
    assert set(report.status_counts.keys()) == {"Warning", "Info", "Healthy", "Skipped"}
    assert all(item.status in insights.VALID_INSIGHT_STATUSES for item in report.items)
    assert all((not item.is_positive) or item.status == "Info" for item in report.items)

    # Check deterministic priority sorting
    rank = {"Warning": 0, "Info": 1, "Healthy": 2, "Skipped": 3}
    keys = [(rank[i.status], i.rule_id) for i in report.items]
    assert keys == sorted(keys)

    # Exactly 7 adjustable threshold rows
    cmp_df = report.threshold_comparison_dataframe()
    assert len(cmp_df) == 7
    assert len(report.thresholds_used_dataframe()) == 7
    assert len(report.fixed_constants_dataframe()) == len(insights.FIXED_RULE_CONSTANTS) == 11

    # Compliance: Plan v2 wording restrictions
    assert "R04_MONTHLY_REVENUE_SPREAD" in items
    assert items["R04_MONTHLY_REVENUE_SPREAD"].title == "Monthly Revenue Spread"
    assert "no seasonality is claimed" in " ".join(items["R04_MONTHLY_REVENUE_SPREAD"].caveats).lower()
    assert "does not establish" in " ".join(items["R10_TOP_PRODUCT_CONCENTRATION"].caveats).lower()
    assert "diversified" not in items["R10_TOP_PRODUCT_CONCENTRATION"].headline.lower()
    assert "holding" in " ".join(items["R11_LONG_TAIL_CATALOG"].caveats).lower()
    assert "unavailable" in " ".join(items["R11_LONG_TAIL_CATALOG"].caveats).lower()
    r11_blob = (
        f"{items['R11_LONG_TAIL_CATALOG'].headline} "
        f"{items['R11_LONG_TAIL_CATALOG'].recommended_action} "
        f"{items['R11_LONG_TAIL_CATALOG'].reason}"
    ).lower()
    assert "remove" not in r11_blob
    assert "clearance" not in r11_blob
    assert "holding cost" not in r11_blob
    assert "pp below threshold" in items["R13_CANCELLATION_VALUE_SHARE"].recommended_action
    assert "not a full-catalog frequency scan" in items["R14_CANCELLATION_OUTLIER_CONC"].observed_fact
    assert "top-10 cancelled skus ranked by value" in " ".join(items["R14_CANCELLATION_OUTLIER_CONC"].caveats).lower()
    assert HISTORICAL_REVENUE_DISCLOSURE in report.disclosures
    assert EXCLUSION_CANCELLATION_DISCLOSURE in report.disclosures

    for item in report.items:
        assert item.observed_fact and item.recommended_action and item.owner and item.kpi_to_track and item.formula
        blob = f"{item.headline} {item.observed_fact} {item.recommended_action} {item.reason}".lower()
        assert "predictive clv" not in blob
        assert "ltv estimate" not in blob
        assert "verified return" not in blob
        assert "roi" not in blob

    # Filter helpers keep top-level counts intact
    assert len(report.filter_items(statuses=["Warning"])) == report.status_counts["Warning"]
    assert len(report.filter_items(positive_only=True)) == report.positive_info_count
    assert len(report.filter_items(keyword="R14_")) == 1
    mkt_items = report.filter_items(categories=["Market & Revenue"])
    assert len(mkt_items) == 4
    assert all(i.category == "Market & Revenue" for i in mkt_items)
    combo_items = report.filter_items(
        statuses=["Info"],
        categories=["Customers & Retention"],
        positive_only=True,
    )
    assert [i.rule_id for i in combo_items] == ["R06_REPEAT_ENGINE"]

    df_out = report.to_dataframe()
    assert len(df_out) == 16
    assert list(df_out.columns) == [
        "rule_id",
        "status",
        "positive_highlight",
        "category",
        "title",
        "headline",
        "observed_fact",
        "recommended_action",
        "reason",
        "owner",
        "kpi_to_track",
        "formula",
        "observed_value",
        "threshold_value",
        "threshold_key",
        "unit",
        "skip_reason",
        "caveats",
    ]


# ---------------------------------------------------------------------------
# Threshold Boundary Tests (Below, Equal To, Above) for All 7 Adjustable Keys
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("threshold_val", "expected_status"),
    [(75.01, "Healthy"), (75.0, "Warning"), (74.99, "Warning")],
)
def test_r01_boundary(threshold_val: float, expected_status: str) -> None:
    report = _run_default(thresholds={"country_concentration_pct": threshold_val})
    assert _by_id(report)["R01_GEO_CONCENTRATION"].status == expected_status


@pytest.mark.parametrize(
    ("threshold_val", "expected_status"),
    [(50.01, "Healthy"), (50.0, "Warning"), (49.99, "Warning")],
)
def test_r05_boundary(threshold_val: float, expected_status: str) -> None:
    report = _run_default(thresholds={"top_customer_pareto_pct": threshold_val})
    assert _by_id(report)["R05_CUSTOMER_CONCENTRATION"].status == expected_status


@pytest.mark.parametrize(
    ("threshold_val", "expected_status"),
    [(22.01, "Warning"), (22.0, "Healthy"), (21.99, "Healthy")],
)
def test_r07_boundary(threshold_val: float, expected_status: str) -> None:
    report = _run_default(thresholds={"m1_retention_warning_pct": threshold_val})
    assert _by_id(report)["R07_M1_RETENTION"].status == expected_status


@pytest.mark.parametrize(
    ("threshold_val", "expected_status"),
    [(15.01, "Healthy"), (15.0, "Warning"), (14.99, "Warning")],
)
def test_r09_boundary(threshold_val: float, expected_status: str) -> None:
    report = _run_default(thresholds={"at_risk_revenue_warning_pct": threshold_val})
    assert _by_id(report)["R09_AT_RISK_REVENUE"].status == expected_status


@pytest.mark.parametrize(
    ("threshold_val", "expected_status"),
    [(20.01, "Healthy"), (20.0, "Warning"), (19.99, "Warning")],
)
def test_r10_boundary(threshold_val: float, expected_status: str) -> None:
    # With 50 SKUs, uniform revenue gives exact 20.0% in Top 10 (10/50 = 20.0%)
    report = _run_default(
        products_df=_base_products(n_skus=50, top10_share_pct=20.0, class_c_count=26),
        thresholds={"top_product_pareto_pct": threshold_val},
    )
    assert _by_id(report)["R10_TOP_PRODUCT_CONCENTRATION"].status == expected_status


@pytest.mark.parametrize(
    ("threshold_val", "expected_status"),
    [(4.01, "Healthy"), (4.0, "Warning"), (3.99, "Warning")],
)
def test_r13_boundary(threshold_val: float, expected_status: str) -> None:
    report = _run_default(thresholds={"cancellation_rate_warning_pct": threshold_val})
    assert _by_id(report)["R13_CANCELLATION_VALUE_SHARE"].status == expected_status


@pytest.mark.parametrize(
    ("threshold_val", "expected_status"),
    [(12.01, "Healthy"), (12.0, "Info"), (11.99, "Info")],
)
def test_r15_boundary(threshold_val: float, expected_status: str) -> None:
    report = _run_default(thresholds={"guest_revenue_info_pct": threshold_val})
    assert _by_id(report)["R15_GUEST_DATA_GAP"].status == expected_status


# ---------------------------------------------------------------------------
# Edge Cases: Empty, Guest-Only, Single-Country, Partial/Truncated, Small Samples, Non-Product
# ---------------------------------------------------------------------------
def test_empty_dataset_handles_all_16_rules_cleanly() -> None:
    empty_rfm = rfm.RFMResult(
        rfm_table=pd.DataFrame(),
        segment_summary=pd.DataFrame(),
        repeat_vs_onetime=pd.DataFrame(),
        snapshot_date=None,
        identified_customer_count=0,
        excluded_guest_rows=0,
        excluded_guest_revenue=0.0,
    )
    report = _run_default(
        kpis=_base_kpis(
            total_revenue=0.0,
            total_orders=0,
            identified_customers=0,
            units_sold=0,
            mean_order_value=0.0,
            median_order_value=0.0,
            guest_revenue=0.0,
            guest_revenue_pct=0.0,
            cancelled_value_share_pct=None,
            cancelled_invoice_count=None,
            partial_months_present=(),
        ),
        monthly_df=pd.DataFrame(),
        peak_month=None,
        trough_month=None,
        country_df=pd.DataFrame(),
        products_df=pd.DataFrame(),
        demand_heatmap=pd.DataFrame(),
        exclusion_audit={},
        top_cancelled_skus=pd.DataFrame(),
        rfm_res=empty_rfm,
        cohort_res=_base_cohort(m1_pct=None, m1_eligible=0, repeat_cnt=0, median_days=None, partial_months=frozenset()),
    )
    items = _by_id(report)
    assert len(items) == 16
    assert items["R16_PARTIAL_MONTH_GUARD"].status == "Healthy"
    assert report.status_counts["Skipped"] == 15


def test_guest_only_and_uk_only_scopes() -> None:
    empty_rfm = rfm.RFMResult(
        rfm_table=pd.DataFrame(),
        segment_summary=pd.DataFrame(),
        repeat_vs_onetime=pd.DataFrame(),
        snapshot_date=None,
        identified_customer_count=0,
        excluded_guest_rows=100,
        excluded_guest_revenue=100_000.0,
    )
    report = _run_default(
        country_df=_base_countries([("United Kingdom", 100_000.0, 200, 500.0)]),
        products_df=_base_products(n_skus=50, top10_share_pct=20.0, class_c_count=26),
        rfm_res=empty_rfm,
        cohort_res=_base_cohort(m1_pct=None, m1_eligible=0, repeat_cnt=0, median_days=None),
    )
    items = _by_id(report)
    for rid in (
        "R01_GEO_CONCENTRATION",
        "R02_INTL_AOV_GAP",
        "R05_CUSTOMER_CONCENTRATION",
        "R06_REPEAT_ENGINE",
        "R07_M1_RETENTION",
        "R08_SECOND_PURCHASE_TIMING",
        "R09_AT_RISK_REVENUE",
    ):
        assert items[rid].status == "Skipped", f"Expected {rid} to be Skipped"
    assert items["R10_TOP_PRODUCT_CONCENTRATION"].status == "Healthy"
    assert items["R15_GUEST_DATA_GAP"].status == "Info"


def test_fixed_triggers_below_and_all_weekdays_active() -> None:
    report = _run_default(
        kpis=_base_kpis(mean_order_value=350.0, median_order_value=300.0),
        monthly_df=_base_monthly(complete_revs=[("2011-01", 10_000.0), ("2011-02", 12_000.0), ("2011-03", 15_000.0)], include_partial=False),
        peak_month={"invoice_month": "2011-03", "revenue": 15_000.0},
        trough_month={"invoice_month": "2011-01", "revenue": 10_000.0},
        country_df=_base_countries([("United Kingdom", 75_000.0, 150, 500.0), ("France", 25_000.0, 40, 625.0)]),
        products_df=_base_products(n_skus=40, top10_share_pct=30.0, class_c_count=10),
        demand_heatmap=_base_heatmap(zero_saturday=False),
        exclusion_audit=_base_audit(cancelled_invoices=10, cancelled_value=10_000.0),
        top_cancelled_skus=_base_cancelled_skus(top1_val=2_000.0, top2_val=1_000.0),
    )
    items = _by_id(report)
    assert items["R02_INTL_AOV_GAP"].status == "Healthy"
    assert items["R03_AOV_WHOLESALE_SKEW"].status == "Healthy"
    assert items["R04_MONTHLY_REVENUE_SPREAD"].status == "Healthy"
    assert items["R11_LONG_TAIL_CATALOG"].status == "Healthy"
    assert items["R14_CANCELLATION_OUTLIER_CONC"].status == "Healthy"
    assert "All 7 weekdays" in items["R12_PEAK_OPERATING_SLOT"].observed_fact


def test_small_sample_guards_and_zero_nan_denominators() -> None:
    report = _run_default(
        kpis=_base_kpis(median_order_value=0.0, cancelled_value_share_pct=float("nan"), partial_months_present=()),
        monthly_df=_base_monthly(complete_revs=[("2011-01", 0.0), ("2011-02", 5_000.0)], include_partial=False),
        country_df=_base_countries([("United Kingdom", 80_000.0, 15, 5_333.33), ("France", 20_000.0, 10, 2_000.0)]),
        products_df=_base_products(n_skus=10, top10_share_pct=100.0, class_c_count=2),
        exclusion_audit=_base_audit(cancelled_invoices=4, cancelled_value=1_000.0),
        rfm_res=_base_rfm(n_cust=20, repeat_cust_pct=70.0, repeat_rev_pct=50.0),
        cohort_res=_base_cohort(repeat_cnt=5, median_days=30.0, partial_months=frozenset()),
    )
    items = _by_id(report)
    assert items["R02_INTL_AOV_GAP"].status == "Skipped"
    assert items["R03_AOV_WHOLESALE_SKEW"].status == "Skipped"
    assert items["R04_MONTHLY_REVENUE_SPREAD"].status == "Skipped"
    assert items["R05_CUSTOMER_CONCENTRATION"].status == "Skipped"
    assert items["R06_REPEAT_ENGINE"].status == "Info"
    assert items["R06_REPEAT_ENGINE"].is_positive is False
    assert items["R08_SECOND_PURCHASE_TIMING"].status == "Skipped"
    assert items["R11_LONG_TAIL_CATALOG"].status == "Skipped"
    assert items["R13_CANCELLATION_VALUE_SHARE"].status == "Skipped"
    assert items["R14_CANCELLATION_OUTLIER_CONC"].status == "Skipped"
    assert items["R16_PARTIAL_MONTH_GUARD"].status == "Healthy"


def test_truncated_window_and_non_product_caveats() -> None:
    report = _run_default(
        kpis=_base_kpis(non_product_rows_present=55),
        cohort_res=_base_cohort(is_truncated=True),
        include_non_product=True,
    )
    items = _by_id(report)
    assert report.is_window_truncated is True
    assert report.include_non_product is True
    assert any("first observed purchase" in c for c in items["R07_M1_RETENTION"].caveats)
    assert any("first observed purchase" in c for c in items["R08_SECOND_PURCHASE_TIMING"].caveats)
    for rid in (
        "R01_GEO_CONCENTRATION",
        "R02_INTL_AOV_GAP",
        "R03_AOV_WHOLESALE_SKEW",
        "R04_MONTHLY_REVENUE_SPREAD",
        "R05_CUSTOMER_CONCENTRATION",
        "R06_REPEAT_ENGINE",
        "R07_M1_RETENTION",
        "R08_SECOND_PURCHASE_TIMING",
        "R09_AT_RISK_REVENUE",
        "R10_TOP_PRODUCT_CONCENTRATION",
        "R11_LONG_TAIL_CATALOG",
        "R13_CANCELLATION_VALUE_SHARE",
        "R14_CANCELLATION_OUTLIER_CONC",
        "R15_GUEST_DATA_GAP",
    ):
        assert any("Non-product codes" in c for c in items[rid].caveats), rid
    assert any("Non-product codes" in d for d in report.disclosures)


# ---------------------------------------------------------------------------
# Real UCI Dataset Reconciliation
# ---------------------------------------------------------------------------
def test_real_uci_baseline_reconciles_with_m4_and_m6_outputs() -> None:
    if not DB_PATH.exists():
        pytest.skip("Real UCI SQLite database not present.")

    opts = repository.get_filter_options(DB_PATH)
    tx = repository.load_transactions(DB_PATH, include_non_product=False)
    excl = repository.load_excluded_transactions(DB_PATH, include_non_product=False)

    total_rev = float(tx["line_revenue"].sum())
    audit = metrics.compute_exclusion_audit_summary(excl, valid_revenue=total_rev)
    kpis = metrics.compute_executive_kpis(
        tx,
        cancelled_value=audit["cancelled_value"],
        cancelled_invoice_count=audit["cancelled_invoice_count"],
    )
    monthly = metrics.compute_monthly_trends(tx)
    peak_m, trough_m = metrics.get_peak_and_trough_complete_months(monthly)
    country = metrics.compute_country_performance(tx)
    products = metrics.compute_product_performance(tx)
    heatmap = metrics.compute_demand_heatmap(tx)
    top_canc = metrics.compute_top_cancelled_skus(excl, top_n=10)
    rfm_res = rfm.compute_rfm_analysis(tx)
    coh_res = cohort.compute_cohort_analysis(
        tx,
        start_date=opts.min_date,
        end_date=opts.max_date,
        dataset_min_date=opts.min_date,
        dataset_max_date=opts.max_date,
    )

    report = insights.evaluate_business_insights(
        kpis=kpis,
        monthly_df=monthly,
        peak_month=peak_m,
        trough_month=trough_m,
        country_df=country,
        products_df=products,
        demand_heatmap=heatmap,
        exclusion_audit=audit,
        top_cancelled_skus=top_canc,
        rfm_res=rfm_res,
        cohort_res=coh_res,
        include_non_product=False,
    )
    items = _by_id(report)

    assert report.status_counts == {"Warning": 4, "Info": 9, "Healthy": 3, "Skipped": 0}
    assert report.positive_info_count == 1
    assert items["R06_REPEAT_ENGINE"].status == "Info"
    assert items["R06_REPEAT_ENGINE"].is_positive is True

    # Exact parity checks for ALL 16 rules against live M4/M6 outputs
    uk_aov = float(country.loc[country["country"] == "United Kingdom", "avg_order_value"].iloc[0])
    nl_aov = float(country.loc[country["country"] != "United Kingdom"].iloc[0]["avg_order_value"])
    rfm_sorted = rfm_res.rfm_table.sort_values(["monetary_value", "customer_id"], ascending=[False, True])
    top10_n = max(1, int(len(rfm_sorted) * 0.10))
    exp_r05 = 100.0 * float(rfm_sorted.head(top10_n)["monetary_value"].sum()) / float(rfm_sorted["monetary_value"].sum())
    exp_r06 = float(rfm_res.repeat_vs_onetime.loc[rfm_res.repeat_vs_onetime["customer_type"] == "Repeat Customers", "revenue_share_pct"].iloc[0])
    exp_r09 = float(rfm_res.segment_summary.loc[rfm_res.segment_summary["segment"] == "At Risk", "revenue_share_pct"].iloc[0])
    exp_r11 = 100.0 * float((products["abc_class"] == "C").sum()) / float(len(products))
    exp_r12 = float(heatmap.to_numpy().max())
    exp_r14 = 100.0 * float(top_canc.head(2)["cancelled_value"].sum()) / float(audit["cancelled_value"])

    expected_all_16: dict[str, tuple[str, float, bool]] = {
        "R01_GEO_CONCENTRATION": ("Warning", float(country.iloc[0]["revenue_share_pct"]), False),
        "R02_INTL_AOV_GAP": ("Info", nl_aov / uk_aov, False),
        "R03_AOV_WHOLESALE_SKEW": ("Info", kpis.mean_order_value / kpis.median_order_value, False),
        "R04_MONTHLY_REVENUE_SPREAD": ("Info", float(peak_m["revenue"]) / float(trough_m["revenue"]), False),
        "R05_CUSTOMER_CONCENTRATION": ("Warning", exp_r05, False),
        "R06_REPEAT_ENGINE": ("Info", exp_r06, True),
        "R07_M1_RETENTION": ("Warning", float(coh_res.summary_kpis["m1_weighted_retention_pct"]), False),
        "R08_SECOND_PURCHASE_TIMING": ("Info", float(coh_res.summary_kpis["median_days_to_second"]), False),
        "R09_AT_RISK_REVENUE": ("Healthy", exp_r09, False),
        "R10_TOP_PRODUCT_CONCENTRATION": ("Healthy", float(products.head(10)["revenue_share_pct"].sum()), False),
        "R11_LONG_TAIL_CATALOG": ("Info", exp_r11, False),
        "R12_PEAK_OPERATING_SLOT": ("Info", exp_r12, False),
        "R13_CANCELLATION_VALUE_SHARE": ("Healthy", float(kpis.cancelled_value_share_pct or 0.0), False),
        "R14_CANCELLATION_OUTLIER_CONC": ("Warning", exp_r14, False),
        "R15_GUEST_DATA_GAP": ("Info", kpis.guest_revenue_pct, False),
        "R16_PARTIAL_MONTH_GUARD": ("Info", 1.0, False),
    }
    for rid, (exp_status, exp_val, exp_pos) in expected_all_16.items():
        item = items[rid]
        assert item.status == exp_status, f"{rid}: expected {exp_status}, got {item.status}"
        assert item.is_positive is exp_pos, f"{rid}: expected is_positive={exp_pos}"
        assert math.isclose(item.observed_value or 0.0, exp_val, abs_tol=1e-9), (
            f"{rid}: expected {exp_val}, got {item.observed_value}"
        )

    assert "23843" in items["R14_CANCELLATION_OUTLIER_CONC"].observed_fact
    assert "22423" in items["R14_CANCELLATION_OUTLIER_CONC"].observed_fact
    assert "not a full-catalog frequency scan" in items["R14_CANCELLATION_OUTLIER_CONC"].observed_fact
    assert "pp below threshold" in items["R13_CANCELLATION_VALUE_SHARE"].recommended_action
    assert "Saturday" in items["R12_PEAK_OPERATING_SLOT"].observed_fact


# ---------------------------------------------------------------------------
# Phase 1 Review Corrections: Fixed Boundaries, Robustness & Real Non-Product
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("intl_aov", "expected_status"),
    [(749.99, "Healthy"), (750.0, "Info"), (750.01, "Info")],
)
def test_r02_fixed_boundary(intl_aov: float, expected_status: str) -> None:
    report = _run_default(
        country_df=_base_countries([("United Kingdom", 75_000.0, 150, 500.0), ("France", 25_000.0, 40, intl_aov)])
    )
    assert _by_id(report)["R02_INTL_AOV_GAP"].status == expected_status


@pytest.mark.parametrize(
    ("mean_aov", "expected_status"),
    [(449.99, "Healthy"), (450.0, "Info"), (450.01, "Info")],
)
def test_r03_fixed_boundary(mean_aov: float, expected_status: str) -> None:
    report = _run_default(kpis=_base_kpis(mean_order_value=mean_aov, median_order_value=300.0))
    assert _by_id(report)["R03_AOV_WHOLESALE_SKEW"].status == expected_status


@pytest.mark.parametrize(
    ("peak_rev", "expected_status"),
    [(19_999.99, "Healthy"), (20_000.0, "Info"), (20_000.01, "Info")],
)
def test_r04_fixed_boundary(peak_rev: float, expected_status: str) -> None:
    monthly = _base_monthly(
        complete_revs=[("2011-01", 10_000.0), ("2011-02", 12_000.0), ("2011-03", peak_rev)],
        include_partial=False,
    )
    report = _run_default(
        monthly_df=monthly,
        peak_month={"invoice_month": "2011-03", "revenue": peak_rev},
        trough_month={"invoice_month": "2011-01", "revenue": 10_000.0},
    )
    assert _by_id(report)["R04_MONTHLY_REVENUE_SPREAD"].status == expected_status


@pytest.mark.parametrize(
    ("class_c_cnt", "expected_status"),
    [(19, "Healthy"), (20, "Info"), (21, "Info")],
)
def test_r11_fixed_boundary(class_c_cnt: int, expected_status: str) -> None:
    report = _run_default(products_df=_base_products(n_skus=40, top10_share_pct=30.0, class_c_count=class_c_cnt))
    assert _by_id(report)["R11_LONG_TAIL_CATALOG"].status == expected_status


@pytest.mark.parametrize(
    ("top1_val", "expected_status"),
    [(3_499.99, "Healthy"), (3_500.0, "Warning"), (3_500.01, "Warning")],
)
def test_r14_fixed_boundary(top1_val: float, expected_status: str) -> None:
    report = _run_default(
        exclusion_audit=_base_audit(cancelled_invoices=10, cancelled_value=10_000.0),
        top_cancelled_skus=_base_cancelled_skus(top1_val=top1_val, top2_val=500.0),
    )
    assert _by_id(report)["R14_CANCELLATION_OUTLIER_CONC"].status == expected_status


def test_r01_ignores_stale_share_handles_nan_and_single_non_uk_country() -> None:
    stale_countries = _base_countries([("France", 80_000.0, 100, 800.0), ("Germany", 20_000.0, 50, 400.0)])
    stale_countries["revenue_share_pct"] = 12.34  # Intentionally stale
    rep = _run_default(country_df=stale_countries, thresholds={"country_concentration_pct": 70.0})
    r01 = _by_id(rep)["R01_GEO_CONCENTRATION"]
    assert r01.status == "Warning"
    assert math.isclose(r01.observed_value or 0.0, 80.0, abs_tol=1e-9)

    nan_countries = stale_countries.copy()
    nan_countries.loc[1, "revenue"] = float("nan")
    assert _by_id(_run_default(country_df=nan_countries))["R01_GEO_CONCENTRATION"].status == "Skipped"

    single_non_uk = _base_countries([("France", 100_000.0, 100, 1_000.0)])
    assert _by_id(_run_default(country_df=single_non_uk))["R01_GEO_CONCENTRATION"].status == "Skipped"


def test_r04_validates_complete_months_and_filters_inf_mom() -> None:
    # Partial month passed as trough_month must skip safely
    rep_partial = _run_default(
        peak_month={"invoice_month": "2011-03", "revenue": 24_000.0},
        trough_month={"invoice_month": "2011-12", "revenue": 3_000.0},
    )
    assert _by_id(rep_partial)["R04_MONTHLY_REVENUE_SPREAD"].status == "Skipped"

    # Missing required field skips safely
    rep_bad_dict = _run_default(peak_month={"invoice_month": "2011-03"}, trough_month={"invoice_month": "2011-01", "revenue": 10_000.0})
    assert _by_id(rep_bad_dict)["R04_MONTHLY_REVENUE_SPREAD"].status == "Skipped"

    # peak < trough skips safely
    rep_swapped = _run_default(
        peak_month={"invoice_month": "2011-01", "revenue": 10_000.0},
        trough_month={"invoice_month": "2011-03", "revenue": 24_000.0},
    )
    assert _by_id(rep_swapped)["R04_MONTHLY_REVENUE_SPREAD"].status == "Skipped"

    # Infinite MoM values are ignored without crashing or printing 'inf'
    inf_monthly = _base_monthly()
    inf_monthly.loc[1, "mom_growth_pct"] = float("inf")
    inf_monthly.loc[2, "mom_growth_pct"] = float("-inf")
    rep_inf = _run_default(monthly_df=inf_monthly)
    r04 = _by_id(rep_inf)["R04_MONTHLY_REVENUE_SPREAD"]
    assert r04.status == "Info"
    assert "inf" not in r04.observed_fact.lower()


def test_r09_r12_r14_nan_inf_misaligned_and_edge_cases() -> None:
    # R09: NaN in Lost segment omits context note safely (no 'nan%')
    rfm_nan_lost = _base_rfm()
    seg_nan_lost = rfm_nan_lost.segment_summary.copy()
    seg_nan_lost.loc[seg_nan_lost["segment"] == "Lost Customers", "revenue_share_pct"] = float("nan")
    rfm_nan_lost = rfm.RFMResult(
        rfm_table=rfm_nan_lost.rfm_table,
        segment_summary=seg_nan_lost,
        repeat_vs_onetime=rfm_nan_lost.repeat_vs_onetime,
        snapshot_date=rfm_nan_lost.snapshot_date,
        identified_customer_count=rfm_nan_lost.identified_customer_count,
        excluded_guest_rows=0,
        excluded_guest_revenue=0.0,
    )
    r09_ok = _by_id(_run_default(rfm_res=rfm_nan_lost))["R09_AT_RISK_REVENUE"]
    assert r09_ok.status == "Healthy"
    assert "nan" not in r09_ok.observed_fact.lower()
    assert "At Risk + Lost" not in r09_ok.observed_fact

    # R09: NaN in At Risk customer_share_pct skips cleanly
    seg_nan_ar = rfm_nan_lost.segment_summary.copy()
    seg_nan_ar.loc[seg_nan_ar["segment"] == "At Risk", "customer_share_pct"] = float("nan")
    rfm_nan_ar = rfm.RFMResult(
        rfm_table=rfm_nan_lost.rfm_table,
        segment_summary=seg_nan_ar,
        repeat_vs_onetime=rfm_nan_lost.repeat_vs_onetime,
        snapshot_date=rfm_nan_lost.snapshot_date,
        identified_customer_count=rfm_nan_lost.identified_customer_count,
        excluded_guest_rows=0,
        excluded_guest_revenue=0.0,
    )
    assert _by_id(_run_default(rfm_res=rfm_nan_ar))["R09_AT_RISK_REVENUE"].status == "Skipped"

    # R12: NaN, inf, and negative heatmap cells skip cleanly
    hm_nan = _base_heatmap().astype(float)
    hm_nan.loc[0, 0] = float("nan")
    assert _by_id(_run_default(demand_heatmap=hm_nan))["R12_PEAK_OPERATING_SLOT"].status == "Skipped"
    hm_inf = _base_heatmap().astype(float)
    hm_inf.loc[0, 0] = float("inf")
    assert _by_id(_run_default(demand_heatmap=hm_inf))["R12_PEAK_OPERATING_SLOT"].status == "Skipped"
    hm_neg = _base_heatmap()
    hm_neg.loc[0, 0] = -1
    assert _by_id(_run_default(demand_heatmap=hm_neg))["R12_PEAK_OPERATING_SLOT"].status == "Skipped"

    # R14: NaN/inf/misaligned values skip cleanly
    assert _by_id(_run_default(exclusion_audit=_base_audit(cancelled_invoices=10, cancelled_value=float("nan"))))["R14_CANCELLATION_OUTLIER_CONC"].status == "Skipped"
    assert _by_id(_run_default(exclusion_audit=_base_audit(cancelled_invoices=10, cancelled_value=float("inf"))))["R14_CANCELLATION_OUTLIER_CONC"].status == "Skipped"
    assert _by_id(_run_default(top_cancelled_skus=_base_cancelled_skus(top1_val=float("nan"), top2_val=500.0)))["R14_CANCELLATION_OUTLIER_CONC"].status == "Skipped"
    assert _by_id(_run_default(exclusion_audit=_base_audit(cancelled_invoices=10, cancelled_value=1_000.0)))["R14_CANCELLATION_OUTLIER_CONC"].status == "Skipped"

    # R14: Single cancelled SKU
    one_sku = pd.DataFrame(
        [{"stock_code": "ONLY1", "description": "Only", "cancelled_invoices": 5, "cancelled_lines": 5, "cancelled_units": 5, "cancelled_value": 2_000.0}]
    )
    r14_one = _by_id(_run_default(exclusion_audit=_base_audit(cancelled_invoices=5, cancelled_value=4_000.0), top_cancelled_skus=one_sku))["R14_CANCELLATION_OUTLIER_CONC"]
    assert r14_one.status == "Warning"
    assert "Top 1 cancelled SKUs" in r14_one.observed_fact
    assert "Highest-frequency SKU" not in r14_one.observed_fact

    # R14: Top-frequency SKU already inside top-2 by value suppresses duplicate frequency note
    freq_in_top2 = pd.DataFrame(
        [
            {"stock_code": "SKU_A", "description": "A", "cancelled_invoices": 50, "cancelled_lines": 50, "cancelled_units": 50, "cancelled_value": 2_000.0},
            {"stock_code": "SKU_B", "description": "B", "cancelled_invoices": 10, "cancelled_lines": 10, "cancelled_units": 10, "cancelled_value": 500.0},
            {"stock_code": "SKU_C", "description": "C", "cancelled_invoices": 2, "cancelled_lines": 2, "cancelled_units": 2, "cancelled_value": 100.0},
        ]
    )
    r14_dup = _by_id(_run_default(exclusion_audit=_base_audit(cancelled_invoices=62, cancelled_value=4_000.0), top_cancelled_skus=freq_in_top2))["R14_CANCELLATION_OUTLIER_CONC"]
    assert "Highest-frequency SKU" not in r14_dup.observed_fact


def test_r16_cohort_only_partial_month_detection() -> None:
    report = _run_default(
        kpis=_base_kpis(partial_months_present=()),
        cohort_res=_base_cohort(partial_months=frozenset({"2011-01"})),
    )
    r16 = _by_id(report)["R16_PARTIAL_MONTH_GUARD"]
    assert r16.status == "Info"
    assert r16.observed_value == 1.0
    assert "2011-01" in r16.headline
    assert report.partial_months_present == ("2011-01",)


def test_real_uci_non_product_inclusion_vs_exclusion_disclosures() -> None:
    if not DB_PATH.exists():
        pytest.skip("Real UCI SQLite database not present.")

    opts = repository.get_filter_options(DB_PATH)

    def _run_uci(incl_np: bool) -> tuple[insights.InsightReport, dict[str, object]]:
        tx = repository.load_transactions(DB_PATH, include_non_product=incl_np)
        excl = repository.load_excluded_transactions(DB_PATH, include_non_product=incl_np)
        total_rev = float(tx["line_revenue"].sum())
        audit = metrics.compute_exclusion_audit_summary(excl, valid_revenue=total_rev)
        kpis = metrics.compute_executive_kpis(
            tx,
            cancelled_value=audit["cancelled_value"],
            cancelled_invoice_count=audit["cancelled_invoice_count"],
        )
        monthly = metrics.compute_monthly_trends(tx)
        peak_m, trough_m = metrics.get_peak_and_trough_complete_months(monthly)
        rep = insights.evaluate_business_insights(
            kpis=kpis,
            monthly_df=monthly,
            peak_month=peak_m,
            trough_month=trough_m,
            country_df=metrics.compute_country_performance(tx),
            products_df=metrics.compute_product_performance(tx),
            demand_heatmap=metrics.compute_demand_heatmap(tx),
            exclusion_audit=audit,
            top_cancelled_skus=metrics.compute_top_cancelled_skus(excl, top_n=10),
            rfm_res=rfm.compute_rfm_analysis(tx),
            cohort_res=cohort.compute_cohort_analysis(
                tx,
                start_date=opts.min_date,
                end_date=opts.max_date,
                dataset_min_date=opts.min_date,
                dataset_max_date=opts.max_date,
            ),
            include_non_product=incl_np,
        )
        return rep, audit

    rep_prod, audit_prod = _run_uci(False)
    rep_all, audit_all = _run_uci(True)

    assert rep_prod.non_product_rows_present == 0
    assert rep_all.non_product_rows_present > 0
    assert float(audit_all["cancelled_value"]) > float(audit_prod["cancelled_value"])  # type: ignore[arg-type]

    # When include_non_product=False, caveat must be absent everywhere
    assert not any("Non-product codes" in d for d in rep_prod.disclosures)
    assert all(not any("Non-product codes" in c for c in item.caveats) for item in rep_prod.items)

    # When include_non_product=True, caveat must appear globally AND on R01-R11 & R13-R15 (incl. R05-R09)
    assert any("Non-product codes" in d for d in rep_all.disclosures)
    items_all = _by_id(rep_all)
    for rid in (
        "R01_GEO_CONCENTRATION",
        "R02_INTL_AOV_GAP",
        "R03_AOV_WHOLESALE_SKEW",
        "R04_MONTHLY_REVENUE_SPREAD",
        "R05_CUSTOMER_CONCENTRATION",
        "R06_REPEAT_ENGINE",
        "R07_M1_RETENTION",
        "R08_SECOND_PURCHASE_TIMING",
        "R09_AT_RISK_REVENUE",
        "R10_TOP_PRODUCT_CONCENTRATION",
        "R11_LONG_TAIL_CATALOG",
        "R13_CANCELLATION_VALUE_SHARE",
        "R14_CANCELLATION_OUTLIER_CONC",
        "R15_GUEST_DATA_GAP",
    ):
        assert any("Non-product codes" in c for c in items_all[rid].caveats), rid
