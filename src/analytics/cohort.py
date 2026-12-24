"""Pure-Python monthly customer cohort retention and second-purchase analytics.

Key guarantees:
  - Guest transactions (is_guest == 1 or null customer_id) are strictly excluded and
    reported in excluded_guest_rows / excluded_guest_revenue.
  - Cohort acquisition month is computed dynamically from MIN(invoice_month) over the
    active filtered identified transactions (never blindly read from customers.cohort_month).
  - Full dataset boundaries (dataset_min_date, dataset_max_date) must come from the active
    dataset metadata and are NEVER inferred from a date-filtered tx_df.
  - Average Observed Revenue per Active Customer reflects historical observed revenue in
    that cohort/month cell divided by active customers in that cell — never CLV or predictive LTV.
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd

_LONG_TABLE_COLUMNS = [
    "cohort_month",
    "cohort_index",
    "activity_month",
    "cohort_size",
    "active_customers",
    "retention_pct",
    "cohort_revenue",
    "avg_observed_revenue_per_active",
    "is_partial_cohort",
    "is_partial_activity_month",
    "is_partial_cell",
]

_CURVE_COLUMNS = [
    "cohort_index",
    "eligible_cohort_count",
    "eligible_active_customers",
    "eligible_cohort_size_sum",
    "weighted_retention_pct",
]

_REPEAT_COLUMNS = [
    "cohort_month",
    "cohort_size",
    "repeat_customers",
    "one_time_customers",
    "repeat_rate_pct",
    "one_time_rate_pct",
    "is_partial_cohort",
]


@dataclass(frozen=True)
class CohortAnalysisResult:
    """Complete cohort retention output bundle for Page 4, exports, and validation."""

    active_customers_matrix: pd.DataFrame
    retention_pct_matrix: pd.DataFrame
    revenue_matrix: pd.DataFrame
    avg_observed_rev_matrix: pd.DataFrame
    partial_cell_mask: pd.DataFrame
    cohort_sizes: pd.Series
    weighted_retention_curve: pd.DataFrame
    cohort_repeat_breakdown: pd.DataFrame
    time_to_second_purchase_days: pd.Series
    long_table: pd.DataFrame
    partial_months: frozenset[str]
    partial_month_reasons: dict[str, tuple[str, ...]]
    is_window_truncated: bool
    summary_kpis: dict[str, Any]
    excluded_guest_rows: int
    excluded_guest_revenue: float


def _parse_date(value: str | date | datetime | None) -> date | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    raw = str(value).strip()
    if not raw:
        return None
    return date.fromisoformat(raw[:10])


def _ym_to_ordinal(ym: str) -> int:
    year, month = str(ym).split("-", 1)
    return int(year) * 12 + (int(month) - 1)


def _ordinal_to_ym(ordinal: int) -> str:
    year = ordinal // 12
    month = (ordinal % 12) + 1
    return f"{year:04d}-{month:02d}"


def _month_bounds(ym: str) -> tuple[date, date]:
    year_str, month_str = str(ym).split("-", 1)
    year, month = int(year_str), int(month_str)
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, 1), date(year, month, last_day)


def _evaluate_partial_months(
    observed_months: list[str],
    tx_flagged_partial_months: frozenset[str],
    ds_start: date,
    ds_end: date,
    win_start: date | None,
    win_end: date | None,
) -> tuple[frozenset[str], dict[str, tuple[str, ...]]]:
    """Apply the single unified completeness rule to every observed calendar month."""
    partial: set[str] = set()
    reasons: dict[str, tuple[str, ...]] = {}

    for ym in observed_months:
        m_start, m_end = _month_bounds(ym)
        m_reasons: list[str] = []

        if ds_start > m_start:
            m_reasons.append("dataset_start")
        if ds_end < m_end:
            m_reasons.append("dataset_end")
        if win_start is not None and win_start > m_start:
            m_reasons.append("window_start")
        if win_end is not None and win_end < m_end:
            m_reasons.append("window_end")
        if ym in tx_flagged_partial_months:
            m_reasons.append("dataset_flag")

        if m_reasons:
            partial.add(ym)
            reasons[ym] = tuple(m_reasons)

    return frozenset(partial), reasons


def _empty_result(
    excluded_guest_rows: int = 0,
    excluded_guest_revenue: float = 0.0,
    is_window_truncated: bool = False,
) -> CohortAnalysisResult:
    empty_matrix = pd.DataFrame()
    return CohortAnalysisResult(
        active_customers_matrix=empty_matrix,
        retention_pct_matrix=empty_matrix.copy(),
        revenue_matrix=empty_matrix.copy(),
        avg_observed_rev_matrix=empty_matrix.copy(),
        partial_cell_mask=empty_matrix.copy(),
        cohort_sizes=pd.Series(dtype="int64", name="cohort_size"),
        weighted_retention_curve=pd.DataFrame(columns=_CURVE_COLUMNS),
        cohort_repeat_breakdown=pd.DataFrame(columns=_REPEAT_COLUMNS),
        time_to_second_purchase_days=pd.Series(dtype="int64", name="days_to_second_purchase"),
        long_table=pd.DataFrame(columns=_LONG_TABLE_COLUMNS),
        partial_months=frozenset(),
        partial_month_reasons={},
        is_window_truncated=is_window_truncated,
        summary_kpis={
            "total_cohorts": 0,
            "complete_cohorts": 0,
            "identified_customers": 0,
            "avg_complete_cohort_size": None,
            "m1_weighted_retention_pct": None,
            "m1_eligible_cohort_count": 0,
            "m1_eligible_active": 0,
            "m1_eligible_cohort_size_sum": 0,
            "m3_weighted_retention_pct": None,
            "m3_eligible_cohort_count": 0,
            "m3_eligible_active": 0,
            "m3_eligible_cohort_size_sum": 0,
            "best_m1_complete_cohort": None,
            "best_m1_complete_retention_pct": None,
            "best_m1_complete_cohort_size": None,
            "repeat_customers_count": 0,
            "excluded_one_time_count": 0,
            "median_days_to_second": None,
            "mean_days_to_second": None,
            "p75_days_to_second": None,
            "same_day_repeat_count": 0,
            "max_cohort_index": None,
            "max_observed_month": None,
        },
        excluded_guest_rows=excluded_guest_rows,
        excluded_guest_revenue=excluded_guest_revenue,
    )


def _compute_time_to_second_purchase(ident: pd.DataFrame) -> tuple[pd.Series, int, int]:
    """Compute calendar-day interval from 1st to 2nd distinct order for repeat customers only.

    Deduplicates lines into distinct orders by (customer_id, invoice_no) using each order's
    earliest actual InvoiceDate timestamp.
    """
    order_first_ts = (
        ident[["customer_id", "invoice_no", "invoice_date"]]
        .assign(_inv_ts=pd.to_datetime(ident["invoice_date"], format="mixed"))
        .groupby(["customer_id", "invoice_no"], as_index=False)["_inv_ts"]
        .min()
        .sort_values(["customer_id", "_inv_ts", "invoice_no"], ascending=[True, True, True])
        .reset_index(drop=True)
    )
    order_first_ts["_ord_rank"] = order_first_ts.groupby("customer_id").cumcount() + 1

    total_cust = int(order_first_ts["customer_id"].nunique())
    first_orders = order_first_ts.loc[order_first_ts["_ord_rank"] == 1, ["customer_id", "_inv_ts"]].rename(
        columns={"_inv_ts": "order_1_ts"}
    )
    second_orders = order_first_ts.loc[order_first_ts["_ord_rank"] == 2, ["customer_id", "_inv_ts"]].rename(
        columns={"_inv_ts": "order_2_ts"}
    )

    if second_orders.empty:
        return pd.Series(dtype="int64", name="days_to_second_purchase"), 0, total_cust

    pairs = first_orders.merge(second_orders, on="customer_id", how="inner")
    days = (pairs["order_2_ts"].dt.normalize() - pairs["order_1_ts"].dt.normalize()).dt.days.astype("int64")
    if (days < 0).any():
        raise AssertionError("Negative days_to_second_purchase detected.")

    repeat_count = int(len(pairs))
    excluded_one_time = total_cust - repeat_count
    days.name = "days_to_second_purchase"
    days.index = pairs["customer_id"].astype(str)
    return days, repeat_count, excluded_one_time


def compute_cohort_analysis(
    tx_df: pd.DataFrame,
    start_date: str | date | datetime | None = None,
    end_date: str | date | datetime | None = None,
    dataset_min_date: str | date | datetime | None = None,
    dataset_max_date: str | date | datetime | None = None,
) -> CohortAnalysisResult:
    """Compute monthly acquisition cohort retention over identified valid transactions.

    `dataset_min_date` and `dataset_max_date` MUST come from the full active dataset metadata
    (e.g., `FilterOptions.min_date` / `FilterOptions.max_date`). When `tx_df` is non-empty,
    omitting either boundary raises ValueError so full dataset boundaries are never inferred
    from a date-filtered transaction slice.
    """
    ds_start = _parse_date(dataset_min_date)
    ds_end = _parse_date(dataset_max_date)
    win_start = _parse_date(start_date)
    win_end = _parse_date(end_date)

    if win_start is not None and win_end is not None and win_start > win_end:
        raise ValueError(f"start_date ({win_start}) cannot be after end_date ({win_end}).")
    if ds_start is not None and ds_end is not None and ds_start > ds_end:
        raise ValueError(f"dataset_min_date ({ds_start}) cannot be after dataset_max_date ({ds_end}).")

    is_window_truncated = bool(
        win_start is not None and ds_start is not None and win_start > ds_start
    )

    if tx_df.empty:
        return _empty_result(is_window_truncated=is_window_truncated)

    if ds_start is None or ds_end is None:
        raise ValueError(
            "dataset_min_date and dataset_max_date must be supplied from the full active dataset; "
            "they are never inferred from a date-filtered transaction DataFrame."
        )

    guest_mask = (tx_df["is_guest"] == 1) | tx_df["customer_id"].isna()
    excluded_guest_rows = int(guest_mask.sum())
    excluded_guest_revenue = float(tx_df.loc[guest_mask, "line_revenue"].sum()) if excluded_guest_rows else 0.0

    ident = tx_df.loc[~guest_mask]
    if ident.empty:
        return _empty_result(
            excluded_guest_rows=excluded_guest_rows,
            excluded_guest_revenue=excluded_guest_revenue,
            is_window_truncated=is_window_truncated,
        )

    # Dynamic cohort acquisition month strictly from active identified transactions
    cust_cohort_map = ident.groupby("customer_id")["invoice_month"].min()
    ident_work = ident[["customer_id", "invoice_no", "invoice_month", "invoice_date", "line_revenue", "is_partial_month"]].copy()
    ident_work["cohort_month"] = ident_work["customer_id"].map(cust_cohort_map).astype(str)
    ident_work["invoice_month"] = ident_work["invoice_month"].astype(str)

    # Calendar month offset (year-boundary safe)
    inv_ord = ident_work["invoice_month"].map(_ym_to_ordinal).astype("int64")
    coh_ord = ident_work["cohort_month"].map(_ym_to_ordinal).astype("int64")
    ident_work["cohort_index"] = (inv_ord - coh_ord).astype("int64")

    # Max observed month boundary: bounded by effective coverage end (never inferring beyond win_end/ds_end)
    eff_end = min(ds_end, win_end) if win_end is not None else ds_end
    tx_max_month = str(ident_work["invoice_month"].max())
    eff_end_month = eff_end.strftime("%Y-%m")
    max_obs_month = max(tx_max_month, eff_end_month) if eff_end_month >= tx_max_month else tx_max_month
    max_obs_ord = _ym_to_ordinal(max_obs_month)

    # Determine all observed months spanned by active dataset window for unified completeness check
    tx_flagged_partial = frozenset(
        tx_df.loc[tx_df["is_partial_month"] == 1, "invoice_month"].dropna().astype(str).unique().tolist()
    )
    cohorts_sorted = sorted(ident_work["cohort_month"].unique().tolist())
    min_coh_ord = _ym_to_ordinal(cohorts_sorted[0])
    all_window_months = [_ordinal_to_ym(o) for o in range(min_coh_ord, max_obs_ord + 1)]

    partial_months, partial_reasons = _evaluate_partial_months(
        observed_months=all_window_months,
        tx_flagged_partial_months=tx_flagged_partial,
        ds_start=ds_start,
        ds_end=ds_end,
        win_start=win_start,
        win_end=win_end,
    )

    # Aggregate observed (cohort_month, cohort_index) cells (full float64 precision)
    agg = (
        ident_work.groupby(["cohort_month", "cohort_index"], as_index=False)
        .agg(
            active_customers=("customer_id", "nunique"),
            cohort_revenue=("line_revenue", "sum"),
        )
    )
    cohort_sizes = (
        agg.loc[agg["cohort_index"] == 0]
        .set_index("cohort_month")["active_customers"]
        .reindex(cohorts_sorted)
        .astype("int64")
    )
    cohort_sizes.name = "cohort_size"

    max_index = int(max_obs_ord - min_coh_ord)
    all_indices = list(range(max_index + 1))

    # Build lookup dicts for dense matrix construction
    active_lookup = {
        (str(r.cohort_month), int(r.cohort_index)): int(r.active_customers)
        for r in agg.itertuples(index=False)
    }
    rev_lookup = {
        (str(r.cohort_month), int(r.cohort_index)): float(r.cohort_revenue)
        for r in agg.itertuples(index=False)
    }

    active_rows: list[dict[int, float]] = []
    ret_rows: list[dict[int, float]] = []
    rev_rows: list[dict[int, float]] = []
    arpr_rows: list[dict[int, float]] = []
    partial_rows: list[dict[int, bool]] = []
    long_records: list[dict[str, Any]] = []

    for c_month in cohorts_sorted:
        c_ord = _ym_to_ordinal(c_month)
        c_size = int(cohort_sizes.loc[c_month])
        is_part_cohort = c_month in partial_months

        act_row: dict[int, float] = {}
        ret_row: dict[int, float] = {}
        rev_row: dict[int, float] = {}
        arpr_row: dict[int, float] = {}
        pm_row: dict[int, bool] = {}

        for k in all_indices:
            target_ord = c_ord + k
            if target_ord > max_obs_ord:
                # Future / out-of-window cell -> strictly NaN
                act_row[k] = np.nan
                ret_row[k] = np.nan
                rev_row[k] = np.nan
                arpr_row[k] = np.nan
                pm_row[k] = False
                continue

            target_month = _ordinal_to_ym(target_ord)
            is_part_act = target_month in partial_months
            is_part_cell = is_part_cohort or is_part_act

            active_cnt = active_lookup.get((c_month, k), 0)
            cell_rev = rev_lookup.get((c_month, k), 0.0)
            ret_pct = (100.0 * active_cnt / c_size) if c_size > 0 else np.nan
            arpr = (cell_rev / active_cnt) if active_cnt > 0 else np.nan

            act_row[k] = float(active_cnt)
            ret_row[k] = ret_pct
            rev_row[k] = cell_rev
            arpr_row[k] = arpr
            pm_row[k] = is_part_cell

            long_records.append(
                {
                    "cohort_month": c_month,
                    "cohort_index": k,
                    "activity_month": target_month,
                    "cohort_size": c_size,
                    "active_customers": active_cnt,
                    "retention_pct": ret_pct,
                    "cohort_revenue": cell_rev,
                    "avg_observed_revenue_per_active": arpr,
                    "is_partial_cohort": is_part_cohort,
                    "is_partial_activity_month": is_part_act,
                    "is_partial_cell": is_part_cell,
                }
            )

        active_rows.append(act_row)
        ret_rows.append(ret_row)
        rev_rows.append(rev_row)
        arpr_rows.append(arpr_row)
        partial_rows.append(pm_row)

    active_matrix = pd.DataFrame(active_rows, index=cohorts_sorted, columns=all_indices, dtype="float64")
    retention_matrix = pd.DataFrame(ret_rows, index=cohorts_sorted, columns=all_indices, dtype="float64")
    revenue_matrix = pd.DataFrame(rev_rows, index=cohorts_sorted, columns=all_indices, dtype="float64")
    avg_rev_matrix = pd.DataFrame(arpr_rows, index=cohorts_sorted, columns=all_indices, dtype="float64")
    partial_mask = pd.DataFrame(partial_rows, index=cohorts_sorted, columns=all_indices, dtype=bool)
    for m in (active_matrix, retention_matrix, revenue_matrix, avg_rev_matrix, partial_mask):
        m.index.name = "cohort_month"
        m.columns.name = "cohort_index"

    long_table = pd.DataFrame(long_records, columns=_LONG_TABLE_COLUMNS)

    # ---------------- Weighted Retention Curve (Per-Index Complete Eligibility E_k) ----------------
    curve_records: list[dict[str, Any]] = []
    for k in all_indices:
        elig = long_table.loc[
            (long_table["cohort_index"] == k)
            & (~long_table["is_partial_cohort"])
            & (~long_table["is_partial_activity_month"])
        ]
        elig_count = int(len(elig))
        elig_active = int(elig["active_customers"].sum()) if elig_count else 0
        elig_size_sum = int(elig["cohort_size"].sum()) if elig_count else 0
        w_ret = (100.0 * elig_active / elig_size_sum) if elig_size_sum > 0 else np.nan
        curve_records.append(
            {
                "cohort_index": k,
                "eligible_cohort_count": elig_count,
                "eligible_active_customers": elig_active,
                "eligible_cohort_size_sum": elig_size_sum,
                "weighted_retention_pct": w_ret,
            }
        )
    weighted_curve = pd.DataFrame(curve_records, columns=_CURVE_COLUMNS)

    # Helper to pull M1 / M3 stats cleanly
    def _curve_stat(idx: int) -> tuple[float | None, int, int, int]:
        sub = weighted_curve.loc[weighted_curve["cohort_index"] == idx]
        if sub.empty:
            return None, 0, 0, 0
        row = sub.iloc[0]
        cnt = int(row["eligible_cohort_count"])
        act = int(row["eligible_active_customers"])
        den = int(row["eligible_cohort_size_sum"])
        pct = float(row["weighted_retention_pct"]) if pd.notna(row["weighted_retention_pct"]) else None
        return pct, cnt, act, den

    m1_pct, m1_cnt, m1_act, m1_den = _curve_stat(1)
    m3_pct, m3_cnt, m3_act, m3_den = _curve_stat(3)

    # Best complete M1 cohort strictly from E_1 (tie-break: cohort_size DESC, cohort_month ASC)
    e1 = long_table.loc[
        (long_table["cohort_index"] == 1)
        & (~long_table["is_partial_cohort"])
        & (~long_table["is_partial_activity_month"])
    ]
    if not e1.empty:
        best_row = e1.sort_values(
            ["retention_pct", "cohort_size", "cohort_month"],
            ascending=[False, False, True],
        ).iloc[0]
        best_m1_cohort: str | None = str(best_row["cohort_month"])
        best_m1_pct: float | None = float(best_row["retention_pct"])
        best_m1_size: int | None = int(best_row["cohort_size"])
    else:
        best_m1_cohort, best_m1_pct, best_m1_size = None, None, None

    # Avg complete cohort size (strictly complete acquisition months)
    complete_cohort_months = [m for m in cohorts_sorted if m not in partial_months]
    avg_complete_size = (
        float(cohort_sizes.loc[complete_cohort_months].mean()) if complete_cohort_months else None
    )

    # ---------------- Repeat vs. One-Time by Acquisition Cohort ----------------
    cust_orders = ident_work.groupby(["customer_id", "cohort_month"], as_index=False)["invoice_no"].nunique()
    cust_orders["is_repeat"] = cust_orders["invoice_no"] >= 2
    rep_agg = cust_orders.groupby("cohort_month", as_index=False).agg(
        cohort_size=("customer_id", "count"),
        repeat_customers=("is_repeat", "sum"),
    )
    rep_agg["cohort_size"] = rep_agg["cohort_size"].astype("int64")
    rep_agg["repeat_customers"] = rep_agg["repeat_customers"].astype("int64")
    rep_agg["one_time_customers"] = rep_agg["cohort_size"] - rep_agg["repeat_customers"]
    rep_agg["repeat_rate_pct"] = np.where(
        rep_agg["cohort_size"] > 0, 100.0 * rep_agg["repeat_customers"] / rep_agg["cohort_size"], 0.0
    )
    rep_agg["one_time_rate_pct"] = np.where(
        rep_agg["cohort_size"] > 0, 100.0 * rep_agg["one_time_customers"] / rep_agg["cohort_size"], 0.0
    )
    rep_agg["is_partial_cohort"] = rep_agg["cohort_month"].isin(partial_months)
    repeat_breakdown = rep_agg.sort_values("cohort_month").reset_index(drop=True)[_REPEAT_COLUMNS]

    # ---------------- Time to Second Purchase (Distinct Orders Only) ----------------
    days_to_2nd, repeat_cnt, one_time_cnt = _compute_time_to_second_purchase(ident_work)
    if not days_to_2nd.empty:
        median_2nd = float(days_to_2nd.median())
        mean_2nd = float(days_to_2nd.mean())
        p75_2nd = float(days_to_2nd.quantile(0.75))
        same_day_cnt = int((days_to_2nd == 0).sum())
    else:
        median_2nd = None
        mean_2nd = None
        p75_2nd = None
        same_day_cnt = 0

    summary_kpis = {
        "total_cohorts": int(len(cohorts_sorted)),
        "complete_cohorts": int(len(complete_cohort_months)),
        "identified_customers": int(cohort_sizes.sum()),
        "avg_complete_cohort_size": avg_complete_size,
        "m1_weighted_retention_pct": m1_pct,
        "m1_eligible_cohort_count": m1_cnt,
        "m1_eligible_active": m1_act,
        "m1_eligible_cohort_size_sum": m1_den,
        "m3_weighted_retention_pct": m3_pct,
        "m3_eligible_cohort_count": m3_cnt,
        "m3_eligible_active": m3_act,
        "m3_eligible_cohort_size_sum": m3_den,
        "best_m1_complete_cohort": best_m1_cohort,
        "best_m1_complete_retention_pct": best_m1_pct,
        "best_m1_complete_cohort_size": best_m1_size,
        "repeat_customers_count": repeat_cnt,
        "excluded_one_time_count": one_time_cnt,
        "median_days_to_second": median_2nd,
        "mean_days_to_second": mean_2nd,
        "p75_days_to_second": p75_2nd,
        "same_day_repeat_count": same_day_cnt,
        "max_cohort_index": max_index,
        "max_observed_month": max_obs_month,
    }

    return CohortAnalysisResult(
        active_customers_matrix=active_matrix,
        retention_pct_matrix=retention_matrix,
        revenue_matrix=revenue_matrix,
        avg_observed_rev_matrix=avg_rev_matrix,
        partial_cell_mask=partial_mask,
        cohort_sizes=cohort_sizes,
        weighted_retention_curve=weighted_curve,
        cohort_repeat_breakdown=repeat_breakdown,
        time_to_second_purchase_days=days_to_2nd,
        long_table=long_table,
        partial_months=partial_months,
        partial_month_reasons=partial_reasons,
        is_window_truncated=is_window_truncated,
        summary_kpis=summary_kpis,
        excluded_guest_rows=excluded_guest_rows,
        excluded_guest_revenue=excluded_guest_revenue,
    )
