"""Deterministic data cleaning pipeline preserving full audit reconciliation."""

from __future__ import annotations

import calendar
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import EXCLUSION_REASON_LABELS, EXPECTED_COLUMNS, NON_PRODUCT_STOCKCODES
from src.data.validator import (
    normalize_customer_id,
    standardize_raw_dataframe,
    validate_raw_dataframe,
)
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

__all__ = [
    "CleaningSummary",
    "CleanedDataset",
    "normalize_customer_id",
    "clean_retail_dataframe",
]


@dataclass(frozen=True)
class CleaningSummary:
    """Reconciliation statistics produced by cleaning a raw dataset."""

    raw_row_count: int
    valid_row_count: int
    excluded_row_count: int
    guest_valid_row_count: int
    identified_valid_row_count: int
    non_product_valid_row_count: int
    product_valid_row_count: int
    exclusion_breakdown: dict[str, int]
    partial_final_month: str | None
    min_invoice_date: str | None
    max_invoice_date: str | None


@dataclass(frozen=True)
class CleanedDataset:
    """Output bundle ready for atomic persistence into SQLite."""

    transactions: pd.DataFrame
    excluded_transactions: pd.DataFrame
    customers: pd.DataFrame
    products: pd.DataFrame
    summary: CleaningSummary


def clean_retail_dataframe(
    raw_df: pd.DataFrame,
    non_product_codes: frozenset[str] = NON_PRODUCT_STOCKCODES,
) -> CleanedDataset:
    """Clean raw UCI Online Retail records without mutating input or silently dropping rows.

    Enforces the exact invariants:
        raw_row_count == len(transactions) + len(excluded_transactions)
        sum(summary.exclusion_breakdown.values()) == len(excluded_transactions)
    """
    report = validate_raw_dataframe(raw_df)
    if not report.is_valid:
        raise ValueError("; ".join(report.errors))

    raw_row_count = int(len(raw_df))
    standardized = standardize_raw_dataframe(raw_df, EXPECTED_COLUMNS)

    qty_vals = standardized["quantity_num"].to_numpy(na_value=np.nan)
    price_vals = standardized["unit_price_num"].to_numpy(na_value=np.nan)
    qty_finite = pd.Series(np.isfinite(qty_vals), index=standardized.index)
    price_finite = pd.Series(np.isfinite(price_vals), index=standardized.index)
    is_fractional_qty = qty_finite & ((standardized["quantity_num"] % 1) != 0)

    # Identify exclusion reasons in strict mutually exclusive priority order
    invalid_schema = (
        standardized["invoice_no"].isna()
        | standardized["stock_code"].isna()
        | standardized["invoice_dt"].isna()
        | (~qty_finite)
        | (~price_finite)
        | is_fractional_qty
    )

    is_exact_dup = standardized.duplicated(keep="first")
    is_cancelled = standardized["invoice_no"].str.upper().str.startswith("C", na=False)
    is_neg_qty_adj = standardized["quantity_num"] < 0
    is_zero_qty = standardized["quantity_num"] == 0
    # Guard against sub-0.0001 prices rounding to 0.0 and violating SQLite CHECK (> 0)
    is_invalid_price = (
        (standardized["unit_price_num"] <= 0)
        | (standardized["unit_price_num"].round(4) <= 0)
        | ((standardized["quantity_num"] * standardized["unit_price_num"].round(4)).round(4) <= 0)
    )

    reason = pd.Series(pd.NA, index=standardized.index, dtype="string")
    # Assign strictly in priority order (only where no higher-priority reason matched)
    reason = reason.mask(invalid_schema, "invalid_schema_value")
    reason = reason.mask(reason.isna() & is_exact_dup, "exact_duplicate")
    reason = reason.mask(reason.isna() & is_cancelled, "cancelled_invoice")
    reason = reason.mask(reason.isna() & is_neg_qty_adj, "negative_quantity_adjustment")
    reason = reason.mask(reason.isna() & is_zero_qty, "zero_quantity_anomaly")
    reason = reason.mask(reason.isna() & is_invalid_price, "invalid_unit_price")

    excl_mask = reason.notna()
    valid_mask = ~excl_mask

    # Build canonical description map from non-null descriptions (preferring most frequent)
    non_null_desc = standardized.loc[
        standardized["stock_code"].notna() & standardized["description"].notna(),
        ["stock_code", "description"],
    ]
    if not non_null_desc.empty:
        desc_counts = (
            non_null_desc.groupby(["stock_code", "description"], as_index=False)
            .size()
            .sort_values(["stock_code", "size", "description"], ascending=[True, False, True])
            .drop_duplicates(subset=["stock_code"], keep="first")
        )
        canonical_desc_map = dict(zip(desc_counts["stock_code"], desc_counts["description"]))
    else:
        canonical_desc_map = {}

    # ---------------- Valid Transactions ----------------
    tx = standardized.loc[valid_mask].copy()
    tx["quantity"] = tx["quantity_num"].round().astype("int64")
    tx["unit_price"] = tx["unit_price_num"].astype("float64").round(4)
    tx["line_revenue"] = (tx["quantity"] * tx["unit_price"]).round(4)
    tx["invoice_month"] = tx["invoice_dt"].dt.strftime("%Y-%m")
    has_frac = tx["invoice_dt"].dt.microsecond != 0
    inv_str = tx["invoice_dt"].dt.strftime("%Y-%m-%d %H:%M:%S")
    if has_frac.any():
        frac_str = tx.loc[has_frac, "invoice_dt"].dt.strftime("%Y-%m-%d %H:%M:%S.%f").str.rstrip("0")
        inv_str = inv_str.copy()
        inv_str.loc[has_frac] = frac_str
    tx["invoice_date"] = inv_str
    tx["day_of_week"] = tx["invoice_dt"].dt.day_of_week.astype("int64")  # 0=Monday .. 6=Sunday
    tx["hour_of_day"] = tx["invoice_dt"].dt.hour.astype("int64")
    tx["is_guest"] = tx["customer_id"].isna().astype("int64")
    tx["is_non_product"] = tx["stock_code"].isin(non_product_codes).astype("int64")

    partial_final_month: str | None = None
    min_invoice_date: str | None = None
    max_invoice_date: str | None = None
    if not tx.empty:
        min_dt = tx["invoice_dt"].min()
        max_dt = tx["invoice_dt"].max()
        min_invoice_date = min_dt.strftime("%Y-%m-%d %H:%M:%S")
        max_invoice_date = max_dt.strftime("%Y-%m-%d %H:%M:%S")
        days_in_last_month = calendar.monthrange(max_dt.year, max_dt.month)[1]
        if max_dt.day < days_in_last_month:
            partial_final_month = max_dt.strftime("%Y-%m")
        tx["is_partial_month"] = (
            (tx["invoice_month"] == partial_final_month).astype("int64") if partial_final_month else 0
        )
    else:
        tx["is_partial_month"] = 0

    transactions = tx[
        [
            "invoice_no",
            "stock_code",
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
    ].reset_index(drop=True)

    # ---------------- Excluded Transactions (Audit) ----------------
    excl = standardized.loc[excl_mask].copy()
    excl["exclusion_reason"] = reason.loc[excl_mask]
    excl["invoice_date"] = excl["invoice_dt"].dt.strftime("%Y-%m-%d %H:%M:%S")
    qty_safe = excl["quantity_num"].fillna(0.0).to_numpy(dtype="float64")
    price_safe = excl["unit_price_num"].fillna(0.0).to_numpy(dtype="float64")
    excl["quantity"] = np.where(np.isfinite(qty_safe), np.round(qty_safe), 0).astype("int64")
    excl["unit_price"] = np.where(np.isfinite(price_safe), price_safe, 0.0).round(4)
    excl["abs_line_value"] = np.abs(excl["quantity"] * excl["unit_price"]).round(4)

    excluded_transactions = excl[
        [
            "invoice_no",
            "stock_code",
            "description",
            "quantity",
            "invoice_date",
            "unit_price",
            "customer_id",
            "country",
            "abs_line_value",
            "exclusion_reason",
        ]
    ].reset_index(drop=True)

    # ---------------- Products Dimension ----------------
    all_codes = pd.concat(
        [
            transactions[["stock_code", "invoice_date"]],
            excluded_transactions.loc[
                excluded_transactions["stock_code"].notna(), ["stock_code", "invoice_date"]
            ],
        ],
        ignore_index=True,
    )
    if not all_codes.empty:
        prod_first = (
            all_codes.groupby("stock_code", as_index=False)["invoice_date"]
            .min()
            .rename(columns={"invoice_date": "first_seen_date"})
        )
        prod_first["description"] = prod_first["stock_code"].map(canonical_desc_map).fillna("Unknown Product")
        prod_first["is_non_product"] = prod_first["stock_code"].isin(non_product_codes).astype("int64")
        products = prod_first[["stock_code", "description", "is_non_product", "first_seen_date"]].reset_index(
            drop=True
        )
    else:
        products = pd.DataFrame(columns=["stock_code", "description", "is_non_product", "first_seen_date"])

    # ---------------- Customers Dimension ----------------
    ident = transactions.loc[transactions["customer_id"].notna()].copy()
    if not ident.empty:
        cust_dates = ident.groupby("customer_id", as_index=False).agg(
            first_purchase_date=("invoice_date", "min"),
            last_purchase_date=("invoice_date", "max"),
            cohort_month=("invoice_month", "min"),
        )
        cust_country = (
            ident.groupby(["customer_id", "country"], as_index=False)
            .size()
            .sort_values(["customer_id", "size", "country"], ascending=[True, False, True])
            .drop_duplicates(subset=["customer_id"], keep="first")[["customer_id", "country"]]
            .rename(columns={"country": "primary_country"})
        )
        customers = cust_dates.merge(cust_country, on="customer_id", how="left")[
            ["customer_id", "primary_country", "first_purchase_date", "last_purchase_date", "cohort_month"]
        ].reset_index(drop=True)
    else:
        customers = pd.DataFrame(
            columns=["customer_id", "primary_country", "first_purchase_date", "last_purchase_date", "cohort_month"]
        )

    # Guarantee zero silent drops and exact breakdown reconciliation
    valid_row_count = int(len(transactions))
    excluded_row_count = int(len(excluded_transactions))
    if raw_row_count != valid_row_count + excluded_row_count:
        raise AssertionError(
            f"Reconciliation failure: raw={raw_row_count}, valid={valid_row_count}, excluded={excluded_row_count}"
        )

    raw_counts = (
        excluded_transactions["exclusion_reason"].value_counts().to_dict()
        if not excluded_transactions.empty
        else {}
    )
    ordered_breakdown = {key: int(raw_counts.get(key, 0)) for key in EXCLUSION_REASON_LABELS}
    if sum(ordered_breakdown.values()) != excluded_row_count:
        raise AssertionError("Exclusion breakdown keys do not match excluded row count.")

    guest_count = int(transactions["is_guest"].sum()) if not transactions.empty else 0
    non_prod_count = int(transactions["is_non_product"].sum()) if not transactions.empty else 0
    summary = CleaningSummary(
        raw_row_count=raw_row_count,
        valid_row_count=valid_row_count,
        excluded_row_count=excluded_row_count,
        guest_valid_row_count=guest_count,
        identified_valid_row_count=valid_row_count - guest_count,
        non_product_valid_row_count=non_prod_count,
        product_valid_row_count=valid_row_count - non_prod_count,
        exclusion_breakdown=ordered_breakdown,
        partial_final_month=partial_final_month,
        min_invoice_date=min_invoice_date,
        max_invoice_date=max_invoice_date,
    )
    logger.info(
        "Cleaned dataset: raw=%d | valid=%d | excluded=%d | breakdown=%s",
        summary.raw_row_count,
        summary.valid_row_count,
        summary.excluded_row_count,
        summary.exclusion_breakdown,
    )
    return CleanedDataset(
        transactions=transactions,
        excluded_transactions=excluded_transactions,
        customers=customers,
        products=products,
        summary=summary,
    )
