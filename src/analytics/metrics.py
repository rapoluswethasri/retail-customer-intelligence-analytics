"""Core store-level retail business performance and product analytics (pure Python)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd


SortMetric = Literal["revenue", "units_sold", "orders"]

_MONTHLY_COLUMNS = [
    "invoice_month",
    "revenue",
    "orders",
    "identified_customers",
    "units_sold",
    "avg_order_value",
    "guest_revenue_pct",
    "is_partial_month",
    "prev_complete_month_revenue",
    "mom_growth_pct",
    "rolling_3m_avg_revenue",
]

_COUNTRY_COLUMNS = [
    "revenue_rank",
    "country",
    "revenue",
    "orders",
    "identified_customers",
    "units_sold",
    "avg_order_value",
    "revenue_share_pct",
    "cumulative_share_pct",
    "is_uk",
]

_PRODUCT_COLUMNS = [
    "stock_code",
    "description",
    "is_non_product",
    "units_sold",
    "revenue",
    "orders",
    "identified_customers",
    "avg_realized_price",
    "revenue_share_pct",
    "cumulative_revenue_pct",
    "abc_class",
]

_CANCELLED_SKU_COLUMNS = [
    "stock_code",
    "description",
    "cancelled_invoices",
    "cancelled_lines",
    "cancelled_units",
    "cancelled_value",
]


@dataclass(frozen=True)
class ExecutiveKPIs:
    """Headline retail performance metrics for the active filter scope.

    Notes:
      - Store-level revenue, orders, units, and order value include valid guest rows.
      - identified_customers strictly counts rows where is_guest == 0 and customer_id is non-null.
      - cancelled_value_share_pct = 100 * cancelled_value / (total_revenue + cancelled_value),
        using 'C'-prefixed cancelled invoices only (never non-'C' zero-priced adjustments).
    """

    total_revenue: float
    total_orders: int
    identified_customers: int
    units_sold: int
    mean_order_value: float
    median_order_value: float
    order_value_iqr: float
    guest_revenue: float
    guest_revenue_pct: float
    guest_order_count: int
    non_product_rows_present: int
    cancelled_value_share_pct: float | None
    cancelled_invoice_count: int | None
    partial_months_present: tuple[str, ...]


def _ym_to_ordinal(ym: str) -> int:
    """Convert 'YYYY-MM' into a monotonic integer month index for consecutive checks."""
    year, month = str(ym).split("-", 1)
    return int(year) * 12 + (int(month) - 1)


def compute_executive_kpis(
    tx_df: pd.DataFrame,
    cancelled_value: float | None = None,
    cancelled_invoice_count: int | None = None,
) -> ExecutiveKPIs:
    """Compute headline store KPIs from filtered valid transactions.

    To ensure accurate cancellation metrics, callers must pass `cancelled_value` and
    `cancelled_invoice_count` computed over the exact same date, country, and
    non-product filter scope as `tx_df` (see `compute_exclusion_audit_summary()`).
    """
    if tx_df.empty:
        cancel_share = None
        if cancelled_value is not None:
            cancel_val = float(cancelled_value)
            cancel_share = 100.0 if cancel_val > 0 else 0.0
        return ExecutiveKPIs(
            total_revenue=0.0,
            total_orders=0,
            identified_customers=0,
            units_sold=0,
            mean_order_value=0.0,
            median_order_value=0.0,
            order_value_iqr=0.0,
            guest_revenue=0.0,
            guest_revenue_pct=0.0,
            guest_order_count=0,
            non_product_rows_present=0,
            cancelled_value_share_pct=cancel_share,
            cancelled_invoice_count=int(cancelled_invoice_count) if cancelled_invoice_count is not None else None,
            partial_months_present=(),
        )

    total_revenue = float(tx_df["line_revenue"].sum())
    order_totals = tx_df.groupby("invoice_no", sort=False)["line_revenue"].sum()
    total_orders = int(len(order_totals))
    units_sold = int(tx_df["quantity"].sum())

    ident_mask = (tx_df["is_guest"] == 0) & tx_df["customer_id"].notna()
    identified_customers = int(tx_df.loc[ident_mask, "customer_id"].nunique())

    guest_mask = tx_df["is_guest"] == 1
    guest_revenue = float(tx_df.loc[guest_mask, "line_revenue"].sum())
    guest_revenue_pct = (100.0 * guest_revenue / total_revenue) if total_revenue > 0 else 0.0
    guest_order_count = int(tx_df.loc[guest_mask, "invoice_no"].nunique())

    mean_aov = (total_revenue / total_orders) if total_orders > 0 else 0.0
    median_aov = float(order_totals.median()) if total_orders > 0 else 0.0
    q25 = float(order_totals.quantile(0.25)) if total_orders > 0 else 0.0
    q75 = float(order_totals.quantile(0.75)) if total_orders > 0 else 0.0
    iqr_aov = q75 - q25

    non_product_rows = int((tx_df["is_non_product"] == 1).sum())
    partial_months = tuple(
        sorted(tx_df.loc[tx_df["is_partial_month"] == 1, "invoice_month"].dropna().astype(str).unique().tolist())
    )

    cancelled_value_share_pct: float | None = None
    if cancelled_value is not None:
        cancel_val = float(cancelled_value)
        denom = total_revenue + cancel_val
        cancelled_value_share_pct = (100.0 * cancel_val / denom) if denom > 0 else 0.0

    return ExecutiveKPIs(
        total_revenue=total_revenue,
        total_orders=total_orders,
        identified_customers=identified_customers,
        units_sold=units_sold,
        mean_order_value=mean_aov,
        median_order_value=median_aov,
        order_value_iqr=iqr_aov,
        guest_revenue=guest_revenue,
        guest_revenue_pct=guest_revenue_pct,
        guest_order_count=guest_order_count,
        non_product_rows_present=non_product_rows,
        cancelled_value_share_pct=cancelled_value_share_pct,
        cancelled_invoice_count=int(cancelled_invoice_count) if cancelled_invoice_count is not None else None,
        partial_months_present=partial_months,
    )


def compute_monthly_trends(tx_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate monthly store metrics with strict consecutive complete-month MoM and 3M avg.

    - Partial months (is_partial_month == 1) always keep NaN for prev_complete_month_revenue,
      mom_growth_pct, and rolling_3m_avg_revenue so incomplete periods never distort comparisons.
    - prev_complete_month_revenue & mom_growth_pct require the exact prior calendar month (m - 1)
      to exist and be complete.
    - rolling_3m_avg_revenue requires m - 2, m - 1, and m to all be consecutive calendar complete months.
    """
    if tx_df.empty:
        return pd.DataFrame(columns=_MONTHLY_COLUMNS)

    grouped = (
        tx_df.groupby("invoice_month", as_index=False)
        .agg(
            revenue=("line_revenue", "sum"),
            orders=("invoice_no", "nunique"),
            units_sold=("quantity", "sum"),
            is_partial_month=("is_partial_month", "max"),
        )
        .sort_values("invoice_month")
        .reset_index(drop=True)
    )

    ident_df = tx_df.loc[(tx_df["is_guest"] == 0) & tx_df["customer_id"].notna()]
    ident_counts = (
        ident_df.groupby("invoice_month")["customer_id"].nunique()
        if not ident_df.empty
        else pd.Series(dtype="int64")
    )
    guest_rev = (
        tx_df.loc[tx_df["is_guest"] == 1].groupby("invoice_month")["line_revenue"].sum()
        if (tx_df["is_guest"] == 1).any()
        else pd.Series(dtype="float64")
    )

    grouped["identified_customers"] = grouped["invoice_month"].map(ident_counts).fillna(0).astype("int64")
    grouped["avg_order_value"] = np.where(
        grouped["orders"] > 0, grouped["revenue"] / grouped["orders"], 0.0
    )
    guest_rev_aligned = grouped["invoice_month"].map(guest_rev).fillna(0.0).astype("float64")
    grouped["guest_revenue_pct"] = np.where(
        grouped["revenue"] > 0, 100.0 * guest_rev_aligned / grouped["revenue"], 0.0
    )

    # Build lookup strictly over complete calendar months
    complete_rev_by_ord: dict[int, float] = {}
    for row in grouped.itertuples(index=False):
        if int(row.is_partial_month) == 0:
            complete_rev_by_ord[_ym_to_ordinal(row.invoice_month)] = float(row.revenue)

    prev_rev_list: list[float] = []
    mom_list: list[float] = []
    roll3_list: list[float] = []

    for row in grouped.itertuples(index=False):
        if int(row.is_partial_month) == 1:
            prev_rev_list.append(np.nan)
            mom_list.append(np.nan)
            roll3_list.append(np.nan)
            continue

        cur_ord = _ym_to_ordinal(row.invoice_month)
        prev_rev = complete_rev_by_ord.get(cur_ord - 1)
        prev2_rev = complete_rev_by_ord.get(cur_ord - 2)

        if prev_rev is not None:
            prev_rev_list.append(prev_rev)
            mom_list.append(100.0 * (float(row.revenue) - prev_rev) / prev_rev if prev_rev > 0 else np.nan)
        else:
            prev_rev_list.append(np.nan)
            mom_list.append(np.nan)

        if prev_rev is not None and prev2_rev is not None:
            roll3_list.append((float(row.revenue) + prev_rev + prev2_rev) / 3.0)
        else:
            roll3_list.append(np.nan)

    grouped["prev_complete_month_revenue"] = prev_rev_list
    grouped["mom_growth_pct"] = mom_list
    grouped["rolling_3m_avg_revenue"] = roll3_list

    return grouped[_MONTHLY_COLUMNS]


def get_peak_and_trough_complete_months(
    monthly_df: pd.DataFrame,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Return (peak_month_dict, trough_month_dict) strictly across complete months."""
    if monthly_df.empty:
        return None, None
    complete = monthly_df.loc[monthly_df["is_partial_month"] == 0]
    if complete.empty:
        return None, None
    peak_idx = complete["revenue"].idxmax()
    trough_idx = complete["revenue"].idxmin()
    return complete.loc[peak_idx].to_dict(), complete.loc[trough_idx].to_dict()


def compute_country_performance(tx_df: pd.DataFrame) -> pd.DataFrame:
    """Rank countries by total valid revenue with order, customer, and share metrics."""
    if tx_df.empty:
        return pd.DataFrame(columns=_COUNTRY_COLUMNS)

    grouped = (
        tx_df.groupby("country", as_index=False)
        .agg(
            revenue=("line_revenue", "sum"),
            orders=("invoice_no", "nunique"),
            units_sold=("quantity", "sum"),
        )
        .sort_values(["revenue", "country"], ascending=[False, True])
        .reset_index(drop=True)
    )

    ident_df = tx_df.loc[(tx_df["is_guest"] == 0) & tx_df["customer_id"].notna()]
    ident_counts = (
        ident_df.groupby("country")["customer_id"].nunique()
        if not ident_df.empty
        else pd.Series(dtype="int64")
    )
    grouped["identified_customers"] = grouped["country"].map(ident_counts).fillna(0).astype("int64")
    grouped["avg_order_value"] = np.where(
        grouped["orders"] > 0, grouped["revenue"] / grouped["orders"], 0.0
    )

    total_rev = float(grouped["revenue"].sum())
    grouped["revenue_share_pct"] = (
        100.0 * grouped["revenue"] / total_rev if total_rev > 0 else 0.0
    )
    grouped["cumulative_share_pct"] = grouped["revenue_share_pct"].cumsum()
    grouped["revenue_rank"] = np.arange(1, len(grouped) + 1, dtype="int64")
    grouped["is_uk"] = grouped["country"] == "United Kingdom"

    return grouped[_COUNTRY_COLUMNS]


def compute_uk_vs_international(tx_df: pd.DataFrame) -> pd.DataFrame:
    """Compare United Kingdom vs. International revenue and order share."""
    cols = ["market", "revenue", "orders", "revenue_share_pct"]
    if tx_df.empty:
        return pd.DataFrame(columns=cols)

    is_uk = tx_df["country"] == "United Kingdom"
    market = pd.Series(np.where(is_uk, "United Kingdom", "International"), index=tx_df.index)
    grouped = (
        tx_df.assign(market=market)
        .groupby("market", as_index=False)
        .agg(revenue=("line_revenue", "sum"), orders=("invoice_no", "nunique"))
        .sort_values(["revenue", "market"], ascending=[False, True])
        .reset_index(drop=True)
    )
    total_rev = float(grouped["revenue"].sum())
    grouped["revenue_share_pct"] = (
        100.0 * grouped["revenue"] / total_rev if total_rev > 0 else 0.0
    )
    return grouped[cols]


def compute_product_performance(tx_df: pd.DataFrame) -> pd.DataFrame:
    """Compute SKU-level metrics and Pareto ABC classification over the full eligible population.

    Note: `min_orders` is intentionally NOT accepted here so display filtering never alters
    revenue shares or ABC class boundaries. Apply `min_orders` only in `get_top_and_bottom_products()`.
    """
    if tx_df.empty:
        return pd.DataFrame(columns=_PRODUCT_COLUMNS)

    grouped = (
        tx_df.groupby("stock_code", as_index=False)
        .agg(
            description=("description", "first"),
            is_non_product=("is_non_product", "max"),
            units_sold=("quantity", "sum"),
            revenue=("line_revenue", "sum"),
            orders=("invoice_no", "nunique"),
        )
        .sort_values(["revenue", "stock_code"], ascending=[False, True])
        .reset_index(drop=True)
    )

    ident_df = tx_df.loc[(tx_df["is_guest"] == 0) & tx_df["customer_id"].notna()]
    ident_counts = (
        ident_df.groupby("stock_code")["customer_id"].nunique()
        if not ident_df.empty
        else pd.Series(dtype="int64")
    )
    grouped["identified_customers"] = grouped["stock_code"].map(ident_counts).fillna(0).astype("int64")
    grouped["avg_realized_price"] = np.where(
        grouped["units_sold"] > 0, grouped["revenue"] / grouped["units_sold"], 0.0
    )

    total_rev = float(grouped["revenue"].sum())
    grouped["revenue_share_pct"] = (
        100.0 * grouped["revenue"] / total_rev if total_rev > 0 else 0.0
    )
    grouped["cumulative_revenue_pct"] = grouped["revenue_share_pct"].cumsum()

    # Standard Pareto ABC: item crossing 80% enters Class A; crossing 95% enters Class B
    prev_cum = grouped["cumulative_revenue_pct"].shift(1, fill_value=0.0)
    grouped["abc_class"] = np.select(
        [prev_cum < 80.0, prev_cum < 95.0],
        ["A", "B"],
        default="C",
    )
    return grouped[_PRODUCT_COLUMNS]


def get_top_and_bottom_products(
    product_df: pd.DataFrame,
    n: int = 10,
    sort_by: SortMetric = "revenue",
    min_orders: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (top_n, bottom_n) display slices without altering full-population ABC or share columns."""
    if sort_by not in {"revenue", "units_sold", "orders"}:
        raise ValueError(f"Unsupported sort_by '{sort_by}'. Expected 'revenue', 'units_sold', or 'orders'.")
    if n <= 0 or product_df.empty:
        empty = pd.DataFrame(columns=product_df.columns)
        return empty, empty

    eligible = product_df.loc[product_df["orders"] >= int(min_orders)]
    if eligible.empty:
        empty = pd.DataFrame(columns=product_df.columns)
        return empty, empty

    top_df = eligible.sort_values([sort_by, "stock_code"], ascending=[False, True]).head(int(n)).reset_index(drop=True)
    bottom_df = eligible.sort_values([sort_by, "stock_code"], ascending=[True, True]).head(int(n)).reset_index(drop=True)
    return top_df, bottom_df


def compute_demand_heatmap(tx_df: pd.DataFrame) -> pd.DataFrame:
    """Return a 7x24 matrix (day_of_week 0..6 x hour_of_day 0..23) of distinct invoices per slot.

    Note: an invoice with line items spanning multiple weekday/hour slots is counted once in
    each slot it touches, so the sum of cells may exceed overall distinct order count.
    """
    all_days = list(range(7))
    all_hours = list(range(24))
    empty = pd.DataFrame(0, index=all_days, columns=all_hours, dtype="int64")
    empty.index.name = "day_of_week"
    empty.columns.name = "hour_of_day"

    if tx_df.empty:
        return empty

    slot_counts = (
        tx_df.groupby(["day_of_week", "hour_of_day"])["invoice_no"]
        .nunique()
        .unstack(fill_value=0)
    )
    return slot_counts.reindex(index=all_days, columns=all_hours, fill_value=0).astype("int64")


def compute_exclusion_audit_summary(
    excl_df: pd.DataFrame,
    valid_revenue: float | None = None,
) -> dict[str, Any]:
    """Summarize 'C'-prefixed cancelled invoices separately from non-'C' negative adjustments.

    Cancelled invoice value calculation (aligned to the caller's filtered `excl_df` scope):
      cancelled_value = SUM(abs_line_value) over rows with exclusion_reason == 'cancelled_invoice'
      cancelled_invoice_count = COUNT(DISTINCT invoice_no) over those same rows
      cancelled_value_share_pct = 100 * cancelled_value / (valid_revenue + cancelled_value)
    """
    if excl_df.empty:
        cancel_share = 0.0 if valid_revenue is not None else None
        return {
            "cancelled_row_count": 0,
            "cancelled_invoice_count": 0,
            "cancelled_units": 0,
            "cancelled_value": 0.0,
            "cancelled_value_share_pct": cancel_share,
            "negative_adj_row_count": 0,
            "negative_adj_units": 0,
            "negative_adj_value": 0.0,
            "zero_qty_row_count": 0,
            "exact_duplicate_row_count": 0,
            "invalid_price_row_count": 0,
            "invalid_schema_row_count": 0,
        }

    cancelled = excl_df.loc[excl_df["exclusion_reason"] == "cancelled_invoice"]
    neg_adj = excl_df.loc[excl_df["exclusion_reason"] == "negative_quantity_adjustment"]

    cancelled_value = float(cancelled["abs_line_value"].sum()) if not cancelled.empty else 0.0
    cancelled_invoice_count = int(cancelled["invoice_no"].nunique()) if not cancelled.empty else 0

    cancelled_value_share_pct: float | None = None
    if valid_revenue is not None:
        denom = float(valid_revenue) + cancelled_value
        cancelled_value_share_pct = (100.0 * cancelled_value / denom) if denom > 0 else 0.0

    counts = excl_df["exclusion_reason"].value_counts().to_dict()
    return {
        "cancelled_row_count": int(len(cancelled)),
        "cancelled_invoice_count": cancelled_invoice_count,
        "cancelled_units": int(cancelled["quantity"].abs().sum()) if not cancelled.empty else 0,
        "cancelled_value": cancelled_value,
        "cancelled_value_share_pct": cancelled_value_share_pct,
        "negative_adj_row_count": int(len(neg_adj)),
        "negative_adj_units": int(neg_adj["quantity"].abs().sum()) if not neg_adj.empty else 0,
        "negative_adj_value": float(neg_adj["abs_line_value"].sum()) if not neg_adj.empty else 0.0,
        "zero_qty_row_count": int(counts.get("zero_quantity_anomaly", 0)),
        "exact_duplicate_row_count": int(counts.get("exact_duplicate", 0)),
        "invalid_price_row_count": int(counts.get("invalid_unit_price", 0)),
        "invalid_schema_row_count": int(counts.get("invalid_schema_value", 0)),
    }


def compute_top_cancelled_skus(excl_df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """Return top SKUs from 'C'-prefixed cancelled_invoice rows only (never non-'C' adjustments)."""
    if excl_df.empty or top_n <= 0:
        return pd.DataFrame(columns=_CANCELLED_SKU_COLUMNS)

    cancelled = excl_df.loc[
        (excl_df["exclusion_reason"] == "cancelled_invoice") & excl_df["stock_code"].notna()
    ].copy()
    if cancelled.empty:
        return pd.DataFrame(columns=_CANCELLED_SKU_COLUMNS)

    cancelled["abs_units"] = cancelled["quantity"].abs()
    cancelled["description"] = cancelled["description"].fillna("Unknown Product")
    grouped = (
        cancelled.groupby("stock_code", as_index=False)
        .agg(
            description=("description", "first"),
            cancelled_invoices=("invoice_no", "nunique"),
            cancelled_lines=("invoice_no", "size"),
            cancelled_units=("abs_units", "sum"),
            cancelled_value=("abs_line_value", "sum"),
        )
        .sort_values(["cancelled_value", "stock_code"], ascending=[False, True])
        .head(int(top_n))
        .reset_index(drop=True)
    )
    return grouped[_CANCELLED_SKU_COLUMNS]
