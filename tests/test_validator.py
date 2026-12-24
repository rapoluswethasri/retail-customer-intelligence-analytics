"""Unit tests for raw schema and data quality validation."""

from __future__ import annotations

import pandas as pd

from src.data.validator import validate_raw_dataframe


def test_validate_missing_columns_and_empty_dataframe() -> None:
    missing_df = pd.DataFrame({"InvoiceNo": ["536365"], "Quantity": [1]})
    report = validate_raw_dataframe(missing_df)
    assert not report.is_valid
    assert "StockCode" in report.missing_columns
    assert "Country" in report.missing_columns

    empty_df = pd.DataFrame(
        columns=[
            "InvoiceNo",
            "StockCode",
            "Description",
            "Quantity",
            "InvoiceDate",
            "UnitPrice",
            "CustomerID",
            "Country",
        ]
    )
    empty_report = validate_raw_dataframe(empty_df)
    assert not empty_report.is_valid
    assert any("0 rows" in err for err in empty_report.errors)


def test_validate_reports_exact_anomalies_and_v2_wording(sample_raw_retail_df: pd.DataFrame) -> None:
    report = validate_raw_dataframe(sample_raw_retail_df)
    assert report.is_valid
    assert report.raw_row_count == 19
    assert report.exact_duplicate_count == 2
    assert report.cancelled_invoice_count == 3  # rows 8, 9, 10 (incl. duplicate before dedupe)
    assert report.negative_qty_non_cancelled_count == 1  # row 11
    assert report.zero_qty_non_cancelled_count == 1  # row 12
    assert report.invalid_date_count == 1  # row 16
    assert report.invalid_price_count == 1  # row 17 (inf)
    assert report.fractional_qty_count == 1  # row 18 (1.5)
    assert report.non_product_row_count == 1  # row 5 ('post')
    assert report.partial_final_month == "2011-12"

    # Cancellation warning must NOT claim verified physical returns
    joined_warnings = " ".join(report.warnings).lower()
    assert "credit memos" in joined_warnings
    assert "does not distinguish pre-shipment cancellations" in joined_warnings
    assert "quarantined for return analysis" not in joined_warnings
    assert "non-'c' negative quantity" in joined_warnings
    assert "zero-quantity anomaly" in joined_warnings
    assert "2011-12" in joined_warnings


def test_validate_extra_columns_warn_and_blank_strings_not_counted_unique(
    sample_raw_retail_df: pd.DataFrame,
) -> None:
    df = sample_raw_retail_df.copy()
    df["ExtraNote"] = "ignored"
    # Blank country string should not inflate unique_countries
    df.loc[df.index[0], "Country"] = "   "
    report = validate_raw_dataframe(df)
    assert report.is_valid
    assert report.extra_columns == ("ExtraNote",)
    assert any("unexpected extra column" in w for w in report.warnings)
    assert report.unique_countries == 2  # United Kingdom, France


def test_validate_full_final_month_not_flagged_partial() -> None:
    df = pd.DataFrame(
        [
            ("536365", "85123A", "ITEM", 2, "2011-11-30 18:00:00", 5.0, "17850", "United Kingdom"),
        ],
        columns=[
            "InvoiceNo",
            "StockCode",
            "Description",
            "Quantity",
            "InvoiceDate",
            "UnitPrice",
            "CustomerID",
            "Country",
        ],
    )
    report = validate_raw_dataframe(df)
    assert report.is_valid
    assert report.partial_final_month is None


def test_validate_does_not_mutate_input_dataframe(sample_raw_retail_df: pd.DataFrame) -> None:
    before = sample_raw_retail_df.copy(deep=True)
    validate_raw_dataframe(sample_raw_retail_df)
    pd.testing.assert_frame_equal(sample_raw_retail_df, before, check_dtype=True, check_exact=True)
