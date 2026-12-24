"""Unit tests for deterministic data cleaning and audit reconciliation."""

from __future__ import annotations

import pandas as pd
import pytest

from config import EXCLUSION_REASON_LABELS
from src.data.cleaner import clean_retail_dataframe
from src.data.validator import validate_raw_dataframe


def test_clean_reconciliation_and_exact_exclusion_breakdown(sample_raw_retail_df: pd.DataFrame) -> None:
    val_report = validate_raw_dataframe(sample_raw_retail_df)
    cleaned = clean_retail_dataframe(sample_raw_retail_df)
    summary = cleaned.summary

    # Core invariants
    assert summary.raw_row_count == 19
    assert summary.valid_row_count == 7
    assert summary.excluded_row_count == 12
    assert summary.raw_row_count == summary.valid_row_count + summary.excluded_row_count
    assert len(cleaned.transactions) == summary.valid_row_count
    assert len(cleaned.excluded_transactions) == summary.excluded_row_count
    assert sum(summary.exclusion_breakdown.values()) == summary.excluded_row_count

    # Exact canonical key order matching config.EXCLUSION_REASON_LABELS
    assert list(summary.exclusion_breakdown.keys()) == list(EXCLUSION_REASON_LABELS.keys())
    assert summary.exclusion_breakdown == {
        "invalid_schema_value": 4,
        "exact_duplicate": 2,
        "cancelled_invoice": 2,
        "negative_quantity_adjustment": 1,
        "zero_quantity_anomaly": 1,
        "invalid_unit_price": 2,
    }
    # Validator and cleaner duplicate counts must match identically
    assert summary.exclusion_breakdown["exact_duplicate"] == val_report.exact_duplicate_count


def test_clean_valid_transaction_properties_and_dimensions(sample_raw_retail_df: pd.DataFrame) -> None:
    cleaned = clean_retail_dataframe(sample_raw_retail_df)
    tx = cleaned.transactions
    summary = cleaned.summary

    # Guest & non-product tagging
    assert summary.guest_valid_row_count == 1
    assert summary.identified_valid_row_count == 6
    assert summary.non_product_valid_row_count == 1
    assert summary.product_valid_row_count == 6

    # All valid rows strictly positive and non-cancelled (SQLite CHECK safety)
    assert (tx["quantity"] > 0).all()
    assert (tx["unit_price"] > 0).all()
    assert (tx["line_revenue"] > 0).all()
    assert not tx["invoice_no"].str.upper().str.startswith("C").any()

    # CustomerID normalization (no '.0' suffix)
    ident_ids = tx.loc[tx["customer_id"].notna(), "customer_id"].tolist()
    assert all(not cid.endswith(".0") for cid in ident_ids)
    assert "17850" in ident_ids

    # Guest customer excluded from customers dimension
    assert set(cleaned.customers["customer_id"].tolist()) == {"17850", "13047", "12583"}
    assert cleaned.customers["customer_id"].notna().all()

    # Canonical description selects most frequent non-null value
    prod_85123a = cleaned.products.loc[cleaned.products["stock_code"] == "85123A", "description"].iloc[0]
    assert prod_85123a == "WHITE HANGING HEART"

    # Non-product flag on normalized uppercase StockCode
    post_row = cleaned.products.loc[cleaned.products["stock_code"] == "POST"].iloc[0]
    assert post_row["is_non_product"] == 1

    # Partial final month flagged strictly on 2011-12
    assert summary.partial_final_month == "2011-12"
    assert tx.loc[tx["invoice_month"] == "2011-12", "is_partial_month"].eq(1).all()
    assert tx.loc[tx["invoice_month"] == "2011-11", "is_partial_month"].eq(0).all()


def test_clean_separates_cancellations_adjustments_and_fractional_qty(
    sample_raw_retail_df: pd.DataFrame,
) -> None:
    cleaned = clean_retail_dataframe(sample_raw_retail_df)
    excl = cleaned.excluded_transactions

    cancelled_invoices = set(excl.loc[excl["exclusion_reason"] == "cancelled_invoice", "invoice_no"].tolist())
    assert cancelled_invoices == {"C536379", "c536380"}

    neg_adj = excl.loc[excl["exclusion_reason"] == "negative_quantity_adjustment"]
    assert len(neg_adj) == 1
    assert neg_adj.iloc[0]["invoice_no"] == "536381"

    zero_anom = excl.loc[excl["exclusion_reason"] == "zero_quantity_anomaly"]
    assert len(zero_anom) == 1
    assert zero_anom.iloc[0]["invoice_no"] == "536382"

    # Fractional quantity & sub-0.0001 price caught cleanly
    inv_schema_invoices = set(
        excl.loc[excl["exclusion_reason"] == "invalid_schema_value", "invoice_no"].dropna().tolist()
    )
    assert "536388" in inv_schema_invoices  # fractional qty 1.5
    assert "536387" in inv_schema_invoices  # inf price

    inv_price_invoices = set(excl.loc[excl["exclusion_reason"] == "invalid_unit_price", "invoice_no"].tolist())
    assert inv_price_invoices == {"536383", "536384"}


def test_clean_raises_on_invalid_schema() -> None:
    bad_df = pd.DataFrame({"InvoiceNo": ["536365"]})
    with pytest.raises(ValueError, match="Missing required column"):
        clean_retail_dataframe(bad_df)


def test_clean_does_not_mutate_input_dataframe(sample_raw_retail_df: pd.DataFrame) -> None:
    before = sample_raw_retail_df.copy(deep=True)
    clean_retail_dataframe(sample_raw_retail_df)
    pd.testing.assert_frame_equal(sample_raw_retail_df, before, check_dtype=True, check_exact=True)
