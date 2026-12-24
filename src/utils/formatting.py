"""Formatting utilities for GBP currency, counts, percentages, and deltas."""

from __future__ import annotations

import math

from config import CURRENCY_SYMBOL


def format_currency(value: float | int | None, decimals: int = 2, compact: bool = False) -> str:
    """Format a monetary value in GBP (£)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    sign = "-" if value < 0 else ""
    abs_val = abs(float(value))
    if compact:
        if abs_val >= 1_000_000_000:
            return f"{sign}{CURRENCY_SYMBOL}{abs_val / 1_000_000_000:.2f}B"
        if abs_val >= 1_000_000:
            return f"{sign}{CURRENCY_SYMBOL}{abs_val / 1_000_000:.2f}M"
        if abs_val >= 1_000:
            return f"{sign}{CURRENCY_SYMBOL}{abs_val / 1_000:.1f}K"
    return f"{sign}{CURRENCY_SYMBOL}{abs_val:,.{decimals}f}"


def format_int(value: float | int | None, compact: bool = False) -> str:
    """Format an integer count with thousands separators or compact suffix."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    abs_val = abs(float(value))
    sign = "-" if value < 0 else ""
    if compact:
        if abs_val >= 1_000_000:
            return f"{sign}{abs_val / 1_000_000:.2f}M"
        if abs_val >= 1_000:
            return f"{sign}{abs_val / 1_000:.1f}K"
    return f"{sign}{int(round(abs_val)):,}"


def format_pct(value: float | int | None, decimals: int = 1, signed: bool = False) -> str:
    """Format a percentage value (expects 0–100 scale)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    if signed:
        return f"{float(value):+.{decimals}f}%"
    return f"{float(value):.{decimals}f}%"


def format_days(value: float | int | None, decimals: int = 1) -> str:
    """Format a duration in days."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    if decimals == 0:
        return f"{int(round(float(value))):,} d"
    return f"{float(value):,.{decimals}f} d"
