"""Unit tests for formula-safe CSV and styled OpenPyXL Excel export utilities."""

from __future__ import annotations

import io

import pandas as pd
import pytest
from openpyxl import load_workbook

from config import MAX_EXCEL_EXPORT_ROWS
from src.utils.exports import (
    build_excel_workbook,
    check_excel_row_limits,
    dataframe_to_csv_bytes,
    sanitize_csv_cell,
    sanitize_sheet_name,
)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("=SUM(A1:A2)", "'=SUM(A1:A2)"),
        ("+1+1", "'+1+1"),
        ("-cmd|calc", "'-cmd|calc"),
        ("@SUM(1,2)", "'@SUM(1,2)"),
        ("-42.5", "'-42.5"),          # String negative sanitized
        ("  =1+1", "'  =1+1"),        # Leading spaces before trigger
        ("\tfoo", "'\tfoo"),          # Leading tab
        ("\rfoo", "'\rfoo"),          # Leading CR
        ("\nfoo", "'\nfoo"),          # Leading LF
        ("\x00=1+1", "'\x00=1+1"),    # Leading NUL control char
        ("\x1f+cmd", "'\x1f+cmd"),    # Leading control char
        ("\x7f@cmd", "'\x7f@cmd"),    # Leading DEL control char
        ("\u00a0=1+1", "'\u00a0=1+1"),  # Leading Unicode NBSP
        ("WHITE HANGING HEART", "WHITE HANGING HEART"),
        ("£12.50", "£12.50"),
        ("", ""),
        (-42.5, -42.5),               # Numeric negative float preserved
        (-10, -10),                   # Numeric negative int preserved
        (None, None),
    ],
)
def test_sanitize_csv_cell_rules(raw: object, expected: object) -> None:
    assert sanitize_csv_cell(raw) == expected


def test_dataframe_to_csv_bytes_preserves_utf8_numeric_negatives_and_immutability() -> None:
    df = pd.DataFrame(
        {
            "label": ["=EVIL()", "£100.00", "  +cmd", "\tline"],
            "amount": [-42.5, 100.0, -0.01, 5.25],
            "count": [-3, 10, 0, 2],
        }
    )
    before = df.copy(deep=True)
    raw_bytes = dataframe_to_csv_bytes(df)

    # Input DataFrame untouched
    pd.testing.assert_frame_equal(df, before, check_dtype=True, check_exact=True)
    # UTF-8 BOM present for Excel compatibility
    assert raw_bytes.startswith(b"\xef\xbb\xbf")

    decoded = raw_bytes.decode("utf-8-sig")
    assert "'=EVIL()" in decoded
    assert "£100.00" in decoded
    assert "'  +cmd" in decoded
    assert "'\tline" in decoded
    assert ",-42.5,-3" in decoded  # numeric negatives untouched


def test_sanitize_sheet_name_length_chars_and_deduplication() -> None:
    used: set[str] = set()
    n1 = sanitize_sheet_name("Sales: Q1/Q2 * Very Long Worksheet Name Here", used)
    n2 = sanitize_sheet_name("Sales: Q1/Q2 * Very Long Worksheet Name Here", used)
    assert len(n1) <= 31
    assert len(n2) <= 31
    assert n1 != n2
    for bad in (":", "\\", "/", "?", "*", "[", "]"):
        assert bad not in n1


def test_build_excel_workbook_styling_formats_and_metadata() -> None:
    df = pd.DataFrame(
        {
            "segment": ["Champions", "=BAD()"],
            "revenue": [1234.5, -50.25],
            "share_pct": [61.3, 12.0],
            "orders": [10, 2],
        }
    )
    xlsx_bytes = build_excel_workbook(
        sheets={"Summary: Test": df},
        metadata={"Scope": "Test run"},
        currency_cols=("revenue",),
        pct_cols=("share_pct",),
        int_cols=("orders",),
    )
    wb = load_workbook(io.BytesIO(xlsx_bytes))
    assert "Summary_ Test" in wb.sheetnames
    assert "Methodology & Notes" in wb.sheetnames

    ws = wb["Summary_ Test"]
    assert ws.freeze_panes == "A2"
    assert ws["A1"].fill.start_color.rgb.endswith("064E3B")
    assert ws["A1"].font.bold is True
    assert ws["B2"].number_format == "£#,##0.00"
    assert ws["C2"].number_format == '0.0"%"'
    assert ws["D2"].number_format == "#,##0"
    assert ws["B3"].value == -50.25  # Numeric negative preserved
    assert ws["A3"].value == "'=BAD()"  # Formula string sanitized


def test_excel_row_limit_exact_boundary_50000_allowed_50001_rejected() -> None:
    df_ok = pd.DataFrame({"id": range(MAX_EXCEL_EXPORT_ROWS)})
    assert check_excel_row_limits({"Exact": df_ok}) == []
    xlsx_bytes = build_excel_workbook(sheets={"Exact": df_ok})
    wb = load_workbook(io.BytesIO(xlsx_bytes), read_only=True)
    ws = wb["Exact"]
    # 50,000 data rows + 1 header row = 50,001 physical Excel rows
    assert ws.max_row == MAX_EXCEL_EXPORT_ROWS + 1
    wb.close()

    df_over = pd.DataFrame({"id": range(MAX_EXCEL_EXPORT_ROWS + 1)})
    assert check_excel_row_limits({"TooBig": df_over}) == [("TooBig", MAX_EXCEL_EXPORT_ROWS + 1)]
    with pytest.raises(ValueError, match=r"TooBig.*50,001 data rows.*CSV"):
        build_excel_workbook(sheets={"TooBig": df_over})
