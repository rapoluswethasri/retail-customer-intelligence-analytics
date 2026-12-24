"""Shared pytest fixtures for the Retail Customer Intelligence Platform tests."""

from __future__ import annotations

import pandas as pd
import pytest


@pytest.fixture()
def sample_raw_retail_df() -> pd.DataFrame:
    """Deterministic synthetic UCI-style dataset covering every M2 edge case.

    Row breakdown (19 raw rows total):
      0  : Valid UK identified sale (CustomerID='17850.0', whitespace padded)
      1  : Valid UK identified sale (repeat customer '17850', diff product, canonical desc test)
      2  : Valid UK identified sale (alt desc for 85123A - minority frequency)
      3  : Valid UK identified sale (same desc for 85123A - majority frequency -> canonical)
      4  : Valid guest sale (CustomerID=None, retained in transactions with is_guest=1)
      5  : Valid non-product sale (StockCode='POST', retained with is_non_product=1)
      6  : Valid partial final month sale (2011-12-09, France, is_partial_month=1)
      7  : Exact duplicate of row 0 (whitespace & .0 variant -> exact_duplicate)
      8  : Cancelled invoice ('C536379', qty=-1 -> cancelled_invoice)
      9  : Duplicate of cancelled invoice row 8 (exact_duplicate takes priority over cancelled_invoice)
      10 : Lowercase 'c' cancelled invoice ('c536380', qty=-2 -> cancelled_invoice)
      11 : Non-'C' negative quantity adjustment ('536381', qty=-5 -> negative_quantity_adjustment)
      12 : Non-'C' zero-quantity anomaly ('536382', qty=0 -> zero_quantity_anomaly)
      13 : Invalid unit price 0.0 ('536383', qty=3 -> invalid_unit_price)
      14 : Rounded-zero unit price 0.00001 ('536384', qty=2 -> invalid_unit_price)
      15 : Missing InvoiceNo ('   ' -> invalid_schema_value)
      16 : Unparseable InvoiceDate ('not-a-date' -> invalid_schema_value)
      17 : Non-finite UnitPrice (float('inf') -> invalid_schema_value)
      18 : Fractional Quantity (1.5 -> invalid_schema_value)

    Expected outcome:
      raw_row_count = 19
      valid_row_count = 7  (rows 0..6: 6 identified, 1 guest; 6 product, 1 non-product)
      excluded_row_count = 12:
        invalid_schema_value         = 4 (rows 15, 16, 17, 18)
        exact_duplicate              = 2 (rows 7, 9)
        cancelled_invoice            = 2 (rows 8, 10)
        negative_quantity_adjustment = 1 (row 11)
        zero_quantity_anomaly        = 1 (row 12)
        invalid_unit_price           = 2 (rows 13, 14)
    """
    rows = [
        # 0: valid identified
        (" 536365 ", "85123A", "WHITE HANGING HEART", 6, "2011-11-01 08:26:00", 2.55, "17850.0", "United Kingdom"),
        # 1: valid identified (missing description -> imputed from canonical)
        ("536366", "85123A", None, 2, "2011-11-05 09:00:00", 2.55, "17850", "United Kingdom"),
        # 2: minority description for 85123A
        ("536367", "85123A", "HEART HOLDER ALT", 1, "2011-11-06 10:00:00", 2.55, "13047", "United Kingdom"),
        # 3: majority description repeat for 85123A
        ("536368", "85123A", "WHITE HANGING HEART", 4, "2011-11-07 11:00:00", 2.55, "13047", "United Kingdom"),
        # 4: valid guest transaction
        ("536369", "71053", "WHITE METAL LANTERN", 3, "2011-11-10 12:15:00", 3.39, None, "United Kingdom"),
        # 5: valid non-product stock code
        ("536370", "post", "POSTAGE", 1, "2011-11-15 14:30:00", 18.00, "12583", "France"),
        # 6: valid row in incomplete December 2011
        ("536371", "22752", "SET 7 BABUSHKA BOXES", 2, "2011-12-09 16:00:00", 7.65, "12583", "France"),
        # 7: exact duplicate of row 0 after standardization
        ("536365", "85123a", "WHITE HANGING HEART", 6, "2011-11-01 08:26:00", 2.55, "17850", " United Kingdom "),
        # 8: cancelled invoice ('C')
        ("C536379", "22752", "SET 7 BABUSHKA BOXES", -1, "2011-11-12 09:41:00", 7.65, "12583", "France"),
        # 9: duplicate of cancelled invoice row 8
        ("C536379", "22752", "SET 7 BABUSHKA BOXES", -1, "2011-11-12 09:41:00", 7.65, "12583", "France"),
        # 10: lowercase 'c' cancelled invoice
        ("c536380", "71053", "WHITE METAL LANTERN", -2, "2011-11-14 10:10:00", 3.39, "13047", "United Kingdom"),
        # 11: non-'C' negative quantity adjustment
        ("536381", "71053", "damaged stock", -5, "2011-11-15 11:00:00", 0.0, None, "United Kingdom"),
        # 12: non-'C' zero-quantity anomaly
        ("536382", "71053", "stock check", 0, "2011-11-16 11:30:00", 3.39, None, "United Kingdom"),
        # 13: zero unit price with positive quantity
        ("536383", "71053", "WHITE METAL LANTERN", 3, "2011-11-17 12:00:00", 0.0, "17850", "United Kingdom"),
        # 14: sub-0.0001 price that rounds to 0.0000
        ("536384", "71053", "WHITE METAL LANTERN", 2, "2011-11-18 12:30:00", 0.00001, "17850", "United Kingdom"),
        # 15: blank InvoiceNo
        ("   ", "71053", "WHITE METAL LANTERN", 1, "2011-11-19 13:00:00", 3.39, "17850", "United Kingdom"),
        # 16: unparseable InvoiceDate
        ("536386", "71053", "WHITE METAL LANTERN", 1, "not-a-date", 3.39, "17850", "United Kingdom"),
        # 17: non-finite UnitPrice
        ("536387", "71053", "WHITE METAL LANTERN", 1, "2011-11-20 13:00:00", float("inf"), "17850", "United Kingdom"),
        # 18: fractional Quantity
        ("536388", "71053", "WHITE METAL LANTERN", 1.5, "2011-11-21 13:00:00", 3.39, "17850", "United Kingdom"),
    ]
    return pd.DataFrame(
        rows,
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
