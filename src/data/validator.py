"""Schema and data quality validation for raw UCI Online Retail datasets."""

from __future__ import annotations

import calendar
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from config import EXPECTED_COLUMNS, NON_PRODUCT_STOCKCODES


@dataclass(frozen=True)
class ValidationReport:
    """Immutable report summarizing raw dataset schema and quality checks."""

    is_valid: bool
    errors: tuple[str, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)
    raw_row_count: int = 0
    column_names: tuple[str, ...] = field(default_factory=tuple)
    missing_columns: tuple[str, ...] = field(default_factory=tuple)
    extra_columns: tuple[str, ...] = field(default_factory=tuple)
    null_counts: dict[str, int] = field(default_factory=dict)
    null_pcts: dict[str, float] = field(default_factory=dict)
    exact_duplicate_count: int = 0
    cancelled_invoice_count: int = 0
    negative_qty_non_cancelled_count: int = 0
    zero_qty_non_cancelled_count: int = 0
    non_positive_price_count: int = 0
    invalid_date_count: int = 0
    invalid_qty_count: int = 0
    invalid_price_count: int = 0
    fractional_qty_count: int = 0
    missing_customer_id_count: int = 0
    non_product_row_count: int = 0
    unique_invoices: int = 0
    unique_customers: int = 0
    unique_products: int = 0
    unique_countries: int = 0
    min_date: str | None = None
    max_date: str | None = None
    partial_final_month: str | None = None


def _is_blank_series(series: pd.Series) -> pd.Series:
    as_str = series.astype("string").str.strip()
    return series.isna() | (as_str == "") | (as_str.str.lower().isin(["nan", "none", "null"]))


def normalize_text(series: pd.Series) -> pd.Series:
    """Strip whitespace and convert blank/literal-null strings to pd.NA."""
    cleaned = series.astype("string").str.strip()
    blank_mask = cleaned.isna() | (cleaned == "") | (cleaned.str.lower().isin(["nan", "none", "null"]))
    return cleaned.mask(blank_mask, pd.NA)


def normalize_customer_id(series: pd.Series) -> pd.Series:
    """Normalize CustomerID to clean string identifiers (no '.0' suffix) or pd.NA."""
    cleaned = (
        series.astype("string")
        .str.strip()
        .str.replace(r"\.0+$", "", regex=True)
    )
    blank_mask = cleaned.isna() | (cleaned == "") | (cleaned.str.lower().isin(["nan", "none", "null"]))
    return cleaned.mask(blank_mask, pd.NA)


def standardize_raw_dataframe(
    raw_df: pd.DataFrame,
    expected_columns: tuple[str, ...] = EXPECTED_COLUMNS,
) -> pd.DataFrame:
    """Return standardized copy of the 8 expected UCI columns without mutating raw_df.

    Shared by validator.py and cleaner.py so duplicate and anomaly counts always agree.
    """
    df = raw_df[list(expected_columns)].copy()
    return pd.DataFrame(
        {
            "invoice_no": normalize_text(df["InvoiceNo"]),
            "stock_code": normalize_text(df["StockCode"]).str.upper(),
            "description": normalize_text(df["Description"]),
            "quantity_num": pd.to_numeric(df["Quantity"], errors="coerce").astype("float64"),
            "invoice_dt": pd.to_datetime(df["InvoiceDate"], errors="coerce", format="mixed"),
            "unit_price_num": pd.to_numeric(df["UnitPrice"], errors="coerce").astype("float64"),
            "customer_id": normalize_customer_id(df["CustomerID"]),
            "country": normalize_text(df["Country"]).fillna("Unknown"),
        },
        index=df.index,
    )


def validate_raw_dataframe(
    df: pd.DataFrame,
    expected_columns: tuple[str, ...] = EXPECTED_COLUMNS,
) -> ValidationReport:
    """Validate schema, types, missing values, duplicates, and domain anomalies."""
    errors: list[str] = []
    warnings: list[str] = []

    col_names = tuple(str(c).strip() for c in df.columns)
    missing_cols = tuple(c for c in expected_columns if c not in col_names)
    extra_cols = tuple(c for c in col_names if c not in expected_columns)
    raw_rows = int(len(df))

    if missing_cols:
        errors.append(
            f"Missing required column(s): {', '.join(missing_cols)}. "
            f"Expected columns: {', '.join(expected_columns)}."
        )
        return ValidationReport(
            is_valid=False,
            errors=tuple(errors),
            warnings=tuple(warnings),
            raw_row_count=raw_rows,
            column_names=col_names,
            missing_columns=missing_cols,
            extra_columns=extra_cols,
        )

    if raw_rows == 0:
        errors.append("Dataset contains 0 rows.")
        return ValidationReport(
            is_valid=False,
            errors=tuple(errors),
            warnings=tuple(warnings),
            raw_row_count=0,
            column_names=col_names,
            missing_columns=missing_cols,
            extra_columns=extra_cols,
        )

    if extra_cols:
        warnings.append(
            f"Ignoring {len(extra_cols)} unexpected extra column(s): {', '.join(extra_cols)}."
        )

    work = df[list(expected_columns)].copy()

    null_counts: dict[str, int] = {}
    null_pcts: dict[str, float] = {}
    for col in expected_columns:
        cnt = int(_is_blank_series(work[col]).sum())
        null_counts[col] = cnt
        null_pcts[col] = round((cnt / raw_rows) * 100.0, 2)

    std = standardize_raw_dataframe(work, expected_columns)
    invoice_str = std["invoice_no"].str.upper()
    stock_str = std["stock_code"]
    qty_num = std["quantity_num"]
    price_num = std["unit_price_num"]
    dates = std["invoice_dt"]

    qty_finite = np.isfinite(qty_num.to_numpy(na_value=np.nan))
    price_finite = np.isfinite(price_num.to_numpy(na_value=np.nan))
    fractional_mask = pd.Series(qty_finite, index=std.index) & ((qty_num % 1) != 0)

    invalid_date_count = int(dates.isna().sum())
    invalid_qty_count = int((~qty_finite).sum())
    invalid_price_count = int((~price_finite).sum())
    fractional_qty_count = int(fractional_mask.sum())
    exact_dup_count = int(std.duplicated(keep="first").sum())

    cancelled_mask = invoice_str.str.startswith("C", na=False)
    cancelled_count = int(cancelled_mask.sum())
    neg_qty_non_cancelled = int((~cancelled_mask & (qty_num < 0)).sum())
    zero_qty_non_cancelled = int((~cancelled_mask & (qty_num == 0)).sum())
    non_pos_price_count = int((price_num <= 0).sum())
    missing_cust_count = null_counts["CustomerID"]
    non_product_count = int(stock_str.isin(NON_PRODUCT_STOCKCODES).sum())

    if invalid_date_count > 0:
        warnings.append(f"{invalid_date_count:,} row(s) have unparseable InvoiceDate values.")
    if invalid_qty_count > 0 or invalid_price_count > 0:
        warnings.append(
            f"{invalid_qty_count:,} invalid/non-finite Quantity and {invalid_price_count:,} "
            "invalid/non-finite UnitPrice value(s) detected."
        )
    if fractional_qty_count > 0:
        warnings.append(
            f"{fractional_qty_count:,} row(s) have fractional Quantity values and will be quarantined."
        )
    if cancelled_count > 0:
        warnings.append(
            f"{cancelled_count:,} cancelled invoice line(s) (InvoiceNo starting with 'C') detected; "
            "they will be quarantined as cancelled invoices (credit memos). "
            "Note: the UCI dataset does not distinguish pre-shipment cancellations from physical returns."
        )
    if neg_qty_non_cancelled > 0:
        warnings.append(
            f"{neg_qty_non_cancelled:,} non-'C' negative quantity row(s) detected; "
            "quarantined separately as inventory/quantity adjustments (not verified customer returns)."
        )
    if zero_qty_non_cancelled > 0:
        warnings.append(
            f"{zero_qty_non_cancelled:,} non-'C' zero-quantity anomaly row(s) detected."
        )
    if missing_cust_count > 0:
        warnings.append(
            f"{missing_cust_count:,} row(s) ({null_pcts['CustomerID']:.1f}%) are missing CustomerID; "
            "valid ones remain in revenue metrics as guest orders and are excluded from customer/RFM/cohort metrics."
        )
    if exact_dup_count > 0:
        warnings.append(f"{exact_dup_count:,} exact duplicate row(s) detected and will be deduplicated.")
    if non_pos_price_count > 0:
        warnings.append(
            f"{non_pos_price_count:,} row(s) have UnitPrice <= 0 and will be excluded from sales revenue."
        )

    valid_dates = dates.dropna()
    min_date_str: str | None = None
    max_date_str: str | None = None
    partial_month: str | None = None
    if not valid_dates.empty:
        min_dt = valid_dates.min()
        max_dt = valid_dates.max()
        min_date_str = min_dt.strftime("%Y-%m-%d %H:%M:%S")
        max_date_str = max_dt.strftime("%Y-%m-%d %H:%M:%S")
        days_in_last_month = calendar.monthrange(max_dt.year, max_dt.month)[1]
        if max_dt.day < days_in_last_month:
            partial_month = max_dt.strftime("%Y-%m")
            warnings.append(
                f"Final month {partial_month} is incomplete (data ends on {max_dt.strftime('%Y-%m-%d')}); "
                "it will be flagged visually and excluded from weakest-month alerts."
            )

    return ValidationReport(
        is_valid=True,
        errors=tuple(errors),
        warnings=tuple(warnings),
        raw_row_count=raw_rows,
        column_names=col_names,
        missing_columns=missing_cols,
        extra_columns=extra_cols,
        null_counts=null_counts,
        null_pcts=null_pcts,
        exact_duplicate_count=exact_dup_count,
        cancelled_invoice_count=cancelled_count,
        negative_qty_non_cancelled_count=neg_qty_non_cancelled,
        zero_qty_non_cancelled_count=zero_qty_non_cancelled,
        non_positive_price_count=non_pos_price_count,
        invalid_date_count=invalid_date_count,
        invalid_qty_count=invalid_qty_count,
        invalid_price_count=invalid_price_count,
        fractional_qty_count=fractional_qty_count,
        missing_customer_id_count=missing_cust_count,
        non_product_row_count=non_product_count,
        unique_invoices=int(invoice_str.dropna().nunique()),
        unique_customers=int(std["customer_id"].dropna().nunique()),
        unique_products=int(stock_str.dropna().nunique()),
        unique_countries=int(normalize_text(work["Country"]).dropna().nunique()),
        min_date=min_date_str,
        max_date=max_date_str,
        partial_final_month=partial_month,
    )
