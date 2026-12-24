"""CSV and styled OpenPyXL Excel export utilities (pure Python, zero Streamlit imports).

Safety & limit guarantees:
  - CSV export writes UTF-8 with BOM (utf-8-sig) and sanitizes string-only cells starting with
    tab/CR/LF or leading whitespace/control chars followed by '=', '+', '-', or '@'.
    Numeric values (including negative ints/floats) remain strictly numeric.
  - Excel export enforces MAX_EXCEL_EXPORT_ROWS (50,000) DATA rows per worksheet, EXCLUDING
    the 1 header row (max 50,001 physical Excel rows per worksheet). Oversized exports raise
    a descriptive ValueError and are NEVER silently truncated.
"""

from __future__ import annotations

import io
import re
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from config import COLORS, MAX_EXCEL_EXPORT_ROWS

_FORMULA_TRIGGERS = ("=", "+", "-", "@")
_INVALID_SHEET_CHARS_RE = re.compile(r"[:\\/?*\[\]]+")

_HEADER_FILL = PatternFill(start_color="064E3B", end_color="064E3B", fill_type="solid")
_HEADER_FONT = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
_ZEBRA_FILL = PatternFill(start_color="F4F8F5", end_color="F4F8F5", fill_type="solid")
_BODY_FONT = Font(name="Calibri", size=10, color="111827")
_THIN_BORDER = Border(
    bottom=Side(border_style="thin", color=COLORS["border"].lstrip("#")),
)
_HEADER_ALIGN = Alignment(horizontal="left", vertical="center", wrap_text=False)


def sanitize_csv_cell(value: Any) -> Any:
    """Neutralize spreadsheet formula injection strictly on string values.

    Numeric types (int, float, bool), dates, and None/NaN pass through untouched so
    negative numbers remain numeric in CSV output.
    """
    if not isinstance(value, str) or not value:
        return value
    if value[0] in ("\t", "\r", "\n"):
        return "'" + value
    idx = 0
    length = len(value)
    while idx < length and (value[idx].isspace() or ord(value[idx]) < 32 or ord(value[idx]) == 127):
        idx += 1
    if idx < length and value[idx] in _FORMULA_TRIGGERS:
        return "'" + value
    return value


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to UTF-8 BOM CSV bytes with formula-safe string sanitization."""
    safe_df = df.copy()
    for col in safe_df.columns:
        dtype = safe_df[col].dtype
        if pd.api.types.is_string_dtype(dtype) or dtype == object:
            safe_df[col] = safe_df[col].map(sanitize_csv_cell)
    return safe_df.to_csv(index=False).encode("utf-8-sig")


def sanitize_sheet_name(raw_name: str, used_names: set[str]) -> str:
    """Produce a valid, unique Excel worksheet name <= 31 characters."""
    cleaned = _INVALID_SHEET_CHARS_RE.sub("_", str(raw_name)).strip().strip("'")
    if not cleaned:
        cleaned = "Sheet"
    base = cleaned[:31]
    candidate = base
    counter = 2
    while candidate.lower() in {u.lower() for u in used_names}:
        suffix = f"_{counter}"
        candidate = f"{base[: 31 - len(suffix)]}{suffix}"
        counter += 1
    used_names.add(candidate)
    return candidate


def _excel_safe_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, str):
        return sanitize_csv_cell(value)
    if hasattr(value, "item"):
        return value.item()
    return value


def _column_number_format(
    col_name: str,
    currency_cols: set[str],
    pct_cols: set[str],
    int_cols: set[str],
) -> str | None:
    if col_name in currency_cols:
        return '£#,##0.00'
    if col_name in pct_cols:
        return '0.0"%"'
    if col_name in int_cols:
        return '#,##0'
    return None


def check_excel_row_limits(
    sheets: Mapping[str, pd.DataFrame],
    max_data_rows: int = MAX_EXCEL_EXPORT_ROWS,
) -> list[tuple[str, int]]:
    """Return list of (sheet_name, row_count) pairs exceeding max_data_rows (excluding header)."""
    oversized: list[tuple[str, int]] = []
    for name, df in sheets.items():
        if len(df) > max_data_rows:
            oversized.append((name, int(len(df))))
    return oversized


def build_excel_workbook(
    sheets: Mapping[str, pd.DataFrame],
    metadata: Mapping[str, Any] | None = None,
    currency_cols: Sequence[str] = (),
    pct_cols: Sequence[str] = (),
    int_cols: Sequence[str] = (),
    max_data_rows: int = MAX_EXCEL_EXPORT_ROWS,
) -> bytes:
    """Build a styled multi-sheet OpenPyXL workbook in memory.

    Limit rule: `max_data_rows` (default 50,000) applies per worksheet to DATA rows,
    EXCLUDING the 1 header row (max 50,001 physical Excel rows per worksheet).
    Never silently truncates; raises ValueError listing any oversized sheet.
    """
    oversized = check_excel_row_limits(sheets, max_data_rows=max_data_rows)
    if oversized:
        details = ", ".join(f"'{name}' ({rows:,} data rows)" for name, rows in oversized)
        raise ValueError(
            f"Excel export exceeds the limit of {max_data_rows:,} data rows per worksheet "
            f"(excluding 1 header row): {details}. Please download CSV instead."
        )

    all_sheets: dict[str, pd.DataFrame] = dict(sheets)
    if metadata:
        meta_df = pd.DataFrame(
            [{"Item": str(k), "Value": str(v)} for k, v in metadata.items()]
        )
        all_sheets["Methodology & Notes"] = meta_df

    wb = Workbook()
    # Remove default blank sheet only after creating real sheets
    default_ws = wb.active
    used_names: set[str] = set()
    cur_set = set(currency_cols)
    pct_set = set(pct_cols)
    int_set = set(int_cols)

    for raw_name, df in all_sheets.items():
        sheet_name = sanitize_sheet_name(raw_name, used_names)
        ws = wb.create_sheet(title=sheet_name)
        ws.views.sheetView[0].showGridLines = True

        headers = [str(c) for c in df.columns]
        if headers:
            ws.append(headers)
            for col_idx in range(1, len(headers) + 1):
                cell = ws.cell(row=1, column=col_idx)
                cell.fill = _HEADER_FILL
                cell.font = _HEADER_FONT
                cell.alignment = _HEADER_ALIGN
            ws.row_dimensions[1].height = 24
            ws.freeze_panes = "A2"
            ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}{max(1, len(df) + 1)}"

            col_formats = [
                _column_number_format(col_name, cur_set, pct_set, int_set)
                for col_name in headers
            ]
            max_widths = [len(h) + 2 for h in headers]

            # Stream values cleanly row by row
            raw_cols = [df[col].tolist() for col in df.columns]
            for row_offset, row_vals in enumerate(zip(*raw_cols), start=2):
                is_even = (row_offset % 2) == 1
                cleaned_row = [_excel_safe_value(v) for v in row_vals]
                ws.append(cleaned_row)
                for col_idx, val in enumerate(cleaned_row, start=1):
                    cell = ws.cell(row=row_offset, column=col_idx)
                    cell.font = _BODY_FONT
                    cell.border = _THIN_BORDER
                    if is_even:
                        cell.fill = _ZEBRA_FILL
                    fmt = col_formats[col_idx - 1]
                    if fmt and isinstance(val, (int, float)) and not isinstance(val, bool):
                        cell.number_format = fmt
                    text_len = len(str(val)) if val is not None else 0
                    if text_len + 2 > max_widths[col_idx - 1]:
                        max_widths[col_idx - 1] = text_len + 2

            for col_idx, width in enumerate(max_widths, start=1):
                ws.column_dimensions[get_column_letter(col_idx)].width = min(max(width, 10), 48)

    if default_ws is not None and len(wb.sheetnames) > 1:
        wb.remove(default_ws)

    buffer = io.BytesIO()
    wb.save(buffer)
    return buffer.getvalue()
