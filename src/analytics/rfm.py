"""Deterministic, tie-safe RFM customer segmentation and repeat vs. one-time analysis.

All monetary metrics reflect observed historical customer revenue strictly within the active
dataset window. They are never predictive Customer Lifetime Value (CLV/LTV) estimates.
Full float64 precision is preserved throughout calculations and reconciliations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import (
    RFM_FREQUENCY_BINS,
    RFM_SEGMENT_ACTIONS,
    RFM_SEGMENT_DESCRIPTIONS,
    RFM_SEGMENT_ORDER,
)

_RFM_TABLE_COLUMNS = [
    "customer_id",
    "snapshot_date",
    "recency_days",
    "frequency_orders",
    "monetary_value",
    "r_score",
    "f_score",
    "m_score",
    "rfm_code",
    "segment",
    "is_repeat_customer",
]

_SEGMENT_SUMMARY_COLUMNS = [
    "segment",
    "customer_count",
    "customer_share_pct",
    "total_historical_revenue",
    "revenue_share_pct",
    "avg_recency_days",
    "avg_frequency_orders",
    "avg_historical_revenue",
    "median_historical_revenue",
    "description",
    "recommended_action",
]

_REPEAT_COLUMNS = [
    "customer_type",
    "customer_count",
    "customer_share_pct",
    "total_orders",
    "order_share_pct",
    "total_units",
    "total_historical_revenue",
    "revenue_share_pct",
    "avg_historical_revenue",
    "avg_order_value",
]


@dataclass(frozen=True)
class RFMResult:
    """Bundled RFM analysis outputs and guest-exclusion reconciliation metadata."""

    rfm_table: pd.DataFrame
    segment_summary: pd.DataFrame
    repeat_vs_onetime: pd.DataFrame
    snapshot_date: str | None
    identified_customer_count: int
    excluded_guest_rows: int
    excluded_guest_revenue: float


def score_recency(series: pd.Series) -> pd.Series:
    """Score recency_days 1–5 (lower days -> higher score) via average percentile ranks.

    Order-independent and tie-safe: identical recency_days always receive the same score.
    """
    if series.empty:
        return pd.Series(dtype="int64", index=series.index)
    pct = series.rank(method="average", pct=True)
    scores = np.select(
        [pct <= 0.20, pct <= 0.40, pct <= 0.60, pct <= 0.80],
        [5, 4, 3, 2],
        default=1,
    )
    return pd.Series(scores, index=series.index, dtype="int64")


def score_monetary(series: pd.Series) -> pd.Series:
    """Score monetary_value 1–5 (higher observed spend -> higher score) via average percentile ranks.

    Order-independent and tie-safe: identical spend always receives the same score.
    """
    if series.empty:
        return pd.Series(dtype="int64", index=series.index)
    pct = series.rank(method="average", pct=True)
    scores = np.select(
        [pct > 0.80, pct > 0.60, pct > 0.40, pct > 0.20],
        [5, 4, 3, 2],
        default=1,
    )
    return pd.Series(scores, index=series.index, dtype="int64")


def score_frequency(
    series: pd.Series,
    bins: tuple[tuple[int, int | None, int], ...] = RFM_FREQUENCY_BINS,
) -> pd.Series:
    """Map integer frequency_orders to 1–5 using explicit, explainable retail order-count bins."""
    if series.empty:
        return pd.Series(dtype="int64", index=series.index)
    vals = series.astype("int64")
    conds = []
    choices = []
    for min_orders, max_orders, score in bins:
        if max_orders is None:
            conds.append(vals >= min_orders)
        else:
            conds.append((vals >= min_orders) & (vals <= max_orders))
        choices.append(int(score))
    result = np.select(conds, choices, default=0)
    if (result == 0).any():
        raise ValueError("Frequency value fell outside configured RFM_FREQUENCY_BINS.")
    return pd.Series(result, index=series.index, dtype="int64")


def assign_rfm_segment(r: int, f: int, m: int) -> str:
    """Assign exactly one RFM segment using strict top-to-bottom priority ordering."""
    if r >= 4 and f >= 4 and m >= 4:
        return "Champions"
    if f >= 4 and r >= 3:
        return "Loyal Customers"
    if r >= 4 and f in (2, 3):
        return "Potential Loyalists"
    if r >= 4 and f == 1:
        return "New Customers"
    if r in (2, 3) and f >= 2:
        return "At Risk"
    return "Lost Customers"


def assign_rfm_segments(rfm_df: pd.DataFrame) -> pd.Series:
    """Vectorized priority-ordered segment mapping matching assign_rfm_segment() identically."""
    if rfm_df.empty:
        return pd.Series(dtype="object", index=rfm_df.index)
    r = rfm_df["r_score"].astype("int64")
    f = rfm_df["f_score"].astype("int64")
    m = rfm_df["m_score"].astype("int64")

    segments = np.select(
        [
            (r >= 4) & (f >= 4) & (m >= 4),
            (f >= 4) & (r >= 3),
            (r >= 4) & (f.isin([2, 3])),
            (r >= 4) & (f == 1),
            (r.isin([2, 3])) & (f >= 2),
        ],
        [
            "Champions",
            "Loyal Customers",
            "Potential Loyalists",
            "New Customers",
            "At Risk",
        ],
        default="Lost Customers",
    )
    return pd.Series(segments, index=rfm_df.index, dtype="object")


def compute_segment_summary(rfm_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate all 6 RFM segments in canonical display order preserving full float precision."""
    if rfm_df.empty:
        rows = [
            {
                "segment": seg,
                "customer_count": 0,
                "customer_share_pct": 0.0,
                "total_historical_revenue": 0.0,
                "revenue_share_pct": 0.0,
                "avg_recency_days": 0.0,
                "avg_frequency_orders": 0.0,
                "avg_historical_revenue": 0.0,
                "median_historical_revenue": 0.0,
                "description": RFM_SEGMENT_DESCRIPTIONS[seg],
                "recommended_action": RFM_SEGMENT_ACTIONS[seg],
            }
            for seg in RFM_SEGMENT_ORDER
        ]
        return pd.DataFrame(rows, columns=_SEGMENT_SUMMARY_COLUMNS)

    grouped = (
        rfm_df.groupby("segment", as_index=False)
        .agg(
            customer_count=("customer_id", "count"),
            total_historical_revenue=("monetary_value", "sum"),
            avg_recency_days=("recency_days", "mean"),
            avg_frequency_orders=("frequency_orders", "mean"),
            avg_historical_revenue=("monetary_value", "mean"),
            median_historical_revenue=("monetary_value", "median"),
        )
    )
    total_customers = int(grouped["customer_count"].sum())
    total_revenue = float(grouped["total_historical_revenue"].sum())

    # Guarantee all 6 segments appear in deterministic canonical order
    ordered_base = pd.DataFrame({"segment": list(RFM_SEGMENT_ORDER)})
    merged = ordered_base.merge(grouped, on="segment", how="left").fillna(
        {
            "customer_count": 0,
            "total_historical_revenue": 0.0,
            "avg_recency_days": 0.0,
            "avg_frequency_orders": 0.0,
            "avg_historical_revenue": 0.0,
            "median_historical_revenue": 0.0,
        }
    )
    merged["customer_count"] = merged["customer_count"].astype("int64")
    merged["customer_share_pct"] = (
        100.0 * merged["customer_count"] / total_customers if total_customers > 0 else 0.0
    )
    merged["revenue_share_pct"] = (
        100.0 * merged["total_historical_revenue"] / total_revenue if total_revenue > 0 else 0.0
    )
    merged["description"] = merged["segment"].map(RFM_SEGMENT_DESCRIPTIONS)
    merged["recommended_action"] = merged["segment"].map(RFM_SEGMENT_ACTIONS)
    return merged[_SEGMENT_SUMMARY_COLUMNS]


def compute_repeat_vs_onetime(tx_df: pd.DataFrame) -> pd.DataFrame:
    """Compare repeat (>=2 orders) vs. one-time (1 order) identified customers."""
    if tx_df.empty:
        return pd.DataFrame(columns=_REPEAT_COLUMNS)

    ident = tx_df.loc[(tx_df["is_guest"] == 0) & tx_df["customer_id"].notna()]
    if ident.empty:
        return pd.DataFrame(columns=_REPEAT_COLUMNS)

    cust_orders = ident.groupby("customer_id", as_index=False).agg(
        order_count=("invoice_no", "nunique"),
        total_units=("quantity", "sum"),
        total_historical_revenue=("line_revenue", "sum"),
    )
    cust_orders["customer_type"] = np.where(
        cust_orders["order_count"] >= 2, "Repeat Customers", "One-Time Customers"
    )

    grouped = cust_orders.groupby("customer_type", as_index=False).agg(
        customer_count=("customer_id", "count"),
        total_orders=("order_count", "sum"),
        total_units=("total_units", "sum"),
        total_historical_revenue=("total_historical_revenue", "sum"),
    )
    # Keep deterministic Repeat-first order
    order_df = pd.DataFrame({"customer_type": ["Repeat Customers", "One-Time Customers"]})
    merged = order_df.merge(grouped, on="customer_type", how="left").fillna(
        {"customer_count": 0, "total_orders": 0, "total_units": 0, "total_historical_revenue": 0.0}
    )
    merged["customer_count"] = merged["customer_count"].astype("int64")
    merged["total_orders"] = merged["total_orders"].astype("int64")
    merged["total_units"] = merged["total_units"].astype("int64")

    tot_cust = int(merged["customer_count"].sum())
    tot_orders = int(merged["total_orders"].sum())
    tot_rev = float(merged["total_historical_revenue"].sum())

    merged["customer_share_pct"] = (
        100.0 * merged["customer_count"] / tot_cust if tot_cust > 0 else 0.0
    )
    merged["order_share_pct"] = (
        100.0 * merged["total_orders"] / tot_orders if tot_orders > 0 else 0.0
    )
    merged["revenue_share_pct"] = (
        100.0 * merged["total_historical_revenue"] / tot_rev if tot_rev > 0 else 0.0
    )
    merged["avg_historical_revenue"] = np.where(
        merged["customer_count"] > 0,
        merged["total_historical_revenue"] / merged["customer_count"],
        0.0,
    )
    merged["avg_order_value"] = np.where(
        merged["total_orders"] > 0,
        merged["total_historical_revenue"] / merged["total_orders"],
        0.0,
    )
    return merged[_REPEAT_COLUMNS]


def compute_order_frequency_distribution(rfm_df: pd.DataFrame) -> pd.DataFrame:
    """Bucket customer counts by order count matching RFM_FREQUENCY_BINS."""
    cols = ["order_bucket", "customer_count", "customer_share_pct"]
    if rfm_df.empty:
        return pd.DataFrame(columns=cols)

    freq = rfm_df["frequency_orders"].astype("int64")
    total = int(len(freq))
    rows = []
    for min_o, max_o, _score in RFM_FREQUENCY_BINS:
        if max_o is None:
            label = f"{min_o}+ orders"
            cnt = int((freq >= min_o).sum())
        elif min_o == max_o:
            label = f"{min_o} order" if min_o == 1 else f"{min_o} orders"
            cnt = int((freq == min_o).sum())
        else:
            label = f"{min_o}–{max_o} orders"
            cnt = int(((freq >= min_o) & (freq <= max_o)).sum())
        rows.append(
            {
                "order_bucket": label,
                "customer_count": cnt,
                "customer_share_pct": (100.0 * cnt / total) if total > 0 else 0.0,
            }
        )
    return pd.DataFrame(rows, columns=cols)


def compute_rfm_analysis(tx_df: pd.DataFrame) -> RFMResult:
    """Compute complete deterministic RFM analysis over identified valid transactions.

    Guest rows (is_guest == 1 or null customer_id) are strictly excluded and reported
    in excluded_guest_rows / excluded_guest_revenue for transparent reconciliation.
    """
    if tx_df.empty:
        empty_rfm = pd.DataFrame(columns=_RFM_TABLE_COLUMNS)
        return RFMResult(
            rfm_table=empty_rfm,
            segment_summary=compute_segment_summary(empty_rfm),
            repeat_vs_onetime=compute_repeat_vs_onetime(tx_df),
            snapshot_date=None,
            identified_customer_count=0,
            excluded_guest_rows=0,
            excluded_guest_revenue=0.0,
        )

    guest_mask = (tx_df["is_guest"] == 1) | tx_df["customer_id"].isna()
    excluded_guest_rows = int(guest_mask.sum())
    excluded_guest_revenue = float(tx_df.loc[guest_mask, "line_revenue"].sum()) if excluded_guest_rows else 0.0

    ident = tx_df.loc[~guest_mask]
    if ident.empty:
        empty_rfm = pd.DataFrame(columns=_RFM_TABLE_COLUMNS)
        return RFMResult(
            rfm_table=empty_rfm,
            segment_summary=compute_segment_summary(empty_rfm),
            repeat_vs_onetime=compute_repeat_vs_onetime(tx_df),
            snapshot_date=None,
            identified_customer_count=0,
            excluded_guest_rows=excluded_guest_rows,
            excluded_guest_revenue=excluded_guest_revenue,
        )

    # Pre-aggregate max ISO date string per customer before parsing to avoid 400K-row datetime parse
    ident_dates = ident["invoice_date"].astype(str).str.slice(0, 10)
    rfm = (
        ident.assign(_inv_date_day=ident_dates)
        .groupby("customer_id", as_index=False)
        .agg(
            last_purchase_day=("_inv_date_day", "max"),
            frequency_orders=("invoice_no", "nunique"),
            monetary_value=("line_revenue", "sum"),
        )
    )
    rfm["customer_id"] = rfm["customer_id"].astype(str)
    rfm["frequency_orders"] = rfm["frequency_orders"].astype("int64")
    rfm["monetary_value"] = rfm["monetary_value"].astype("float64")

    last_purchase_dt = pd.to_datetime(rfm["last_purchase_day"], format="%Y-%m-%d")
    snapshot_dt = last_purchase_dt.max() + pd.Timedelta(days=1)
    snapshot_str = snapshot_dt.strftime("%Y-%m-%d")

    rfm["snapshot_date"] = snapshot_str
    rfm["recency_days"] = (snapshot_dt - last_purchase_dt).dt.days.astype("int64")
    rfm["r_score"] = score_recency(rfm["recency_days"])
    rfm["f_score"] = score_frequency(rfm["frequency_orders"])
    rfm["m_score"] = score_monetary(rfm["monetary_value"])
    rfm["rfm_code"] = (
        rfm["r_score"].astype(str) + rfm["f_score"].astype(str) + rfm["m_score"].astype(str)
    )
    rfm["segment"] = assign_rfm_segments(rfm)
    rfm["is_repeat_customer"] = (rfm["frequency_orders"] >= 2).astype("int64")

    rfm_table = (
        rfm[_RFM_TABLE_COLUMNS]
        .sort_values(["monetary_value", "customer_id"], ascending=[False, True])
        .reset_index(drop=True)
    )
    return RFMResult(
        rfm_table=rfm_table,
        segment_summary=compute_segment_summary(rfm_table),
        repeat_vs_onetime=compute_repeat_vs_onetime(tx_df),
        snapshot_date=snapshot_str,
        identified_customer_count=int(len(rfm_table)),
        excluded_guest_rows=excluded_guest_rows,
        excluded_guest_revenue=excluded_guest_revenue,
    )
