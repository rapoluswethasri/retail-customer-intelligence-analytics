"""Rule-based, evidence-bound business insights engine (pure Python, zero Streamlit imports).

Design guarantees (M8 Plan v2):
  - Evaluates exactly 16 deterministic rules (R01–R16) over already-computed M4/M6 outputs.
  - Emits strictly four standardized statuses: 'Warning', 'Info', 'Healthy', and 'Skipped'.
    Positive factual highlights use status='Info' with is_positive=True (never a 5th status).
  - Exposes strictly the 7 existing DEFAULT_INSIGHT_THRESHOLDS keys as user-adjustable inputs;
    all other cutoffs and minimum sample guards are fixed module constants.
  - Clearly separates Observed Facts from Recommended Actions, with owner and KPI to track.
  - Zero predictive CLV/LTV claims, zero seasonality claims from ~1 year of data, zero
    cost/margin/inventory-overhead claims, and explicit cancellation vs. return disclosure.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd

from config import (
    DEFAULT_INSIGHT_THRESHOLDS,
    EXCLUSION_CANCELLATION_DISCLOSURE,
    HISTORICAL_REVENUE_DISCLOSURE,
)
from src.analytics.cohort import CohortAnalysisResult
from src.analytics.metrics import ExecutiveKPIs
from src.analytics.rfm import RFMResult
from src.utils.formatting import format_currency, format_days, format_int, format_pct

InsightStatus = Literal["Warning", "Info", "Healthy", "Skipped"]
InsightCategory = Literal[
    "Market & Revenue",
    "Customers & Retention",
    "Products & Operations",
    "Data Quality & Risk",
]

VALID_INSIGHT_STATUSES: tuple[InsightStatus, ...] = ("Warning", "Info", "Healthy", "Skipped")
VALID_INSIGHT_CATEGORIES: tuple[InsightCategory, ...] = (
    "Market & Revenue",
    "Customers & Retention",
    "Products & Operations",
    "Data Quality & Risk",
)

_STATUS_SORT_ORDER: dict[InsightStatus, int] = {
    "Warning": 0,
    "Info": 1,
    "Healthy": 2,
    "Skipped": 3,
}

_DAY_NAMES: tuple[str, ...] = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)

# ---------------------------------------------------------------------------
# User-Adjustable Threshold Bounds (STRICTLY the 7 DEFAULT_INSIGHT_THRESHOLDS)
# ---------------------------------------------------------------------------
ADJUSTABLE_THRESHOLD_BOUNDS: dict[str, tuple[float, float]] = {
    "country_concentration_pct": (10.0, 100.0),
    "top_customer_pareto_pct": (10.0, 100.0),
    "top_product_pareto_pct": (5.0, 100.0),
    "cancellation_rate_warning_pct": (0.5, 50.0),
    "m1_retention_warning_pct": (1.0, 100.0),
    "at_risk_revenue_warning_pct": (1.0, 100.0),
    "guest_revenue_info_pct": (1.0, 100.0),
}

ADJUSTABLE_THRESHOLD_LABELS: dict[str, str] = {
    "country_concentration_pct": "Top Country Revenue Share (%)",
    "top_customer_pareto_pct": "Top 10% Customer Revenue Share (%)",
    "top_product_pareto_pct": "Top 10 SKU Revenue Share (%)",
    "cancellation_rate_warning_pct": "Cancelled Invoice Value Share Threshold (%)",
    "m1_retention_warning_pct": "Weighted M1 Retention Warning (%)",
    "at_risk_revenue_warning_pct": "At Risk Segment Revenue Share (%)",
    "guest_revenue_info_pct": "Guest Revenue Share Info (%)",
}

# ---------------------------------------------------------------------------
# Fixed Rule Constants & Minimum Sample Guards (Non-Editable)
# ---------------------------------------------------------------------------
FIXED_INTL_AOV_RATIO = 1.5
FIXED_AOV_SKEW_RATIO = 1.5
FIXED_MONTHLY_SPREAD_RATIO = 2.0
FIXED_CLASS_C_SKU_SHARE_PCT = 50.0
FIXED_CANCEL_TOP2_SHARE_PCT = 40.0

MIN_ORDERS_INTL_AOV = 20
MIN_COMPLETE_MONTHS_SPREAD = 3
MIN_CUSTOMERS_CONCENTRATION = 30
MIN_REPEAT_CUSTOMERS_TIMING = 10
MIN_SKUS_LONG_TAIL = 20
MIN_CANCELLED_INVOICES_OUTLIER = 5

FIXED_RULE_CONSTANTS: dict[str, float | int] = {
    "FIXED_INTL_AOV_RATIO": FIXED_INTL_AOV_RATIO,
    "FIXED_AOV_SKEW_RATIO": FIXED_AOV_SKEW_RATIO,
    "FIXED_MONTHLY_SPREAD_RATIO": FIXED_MONTHLY_SPREAD_RATIO,
    "FIXED_CLASS_C_SKU_SHARE_PCT": FIXED_CLASS_C_SKU_SHARE_PCT,
    "FIXED_CANCEL_TOP2_SHARE_PCT": FIXED_CANCEL_TOP2_SHARE_PCT,
    "MIN_ORDERS_INTL_AOV": MIN_ORDERS_INTL_AOV,
    "MIN_COMPLETE_MONTHS_SPREAD": MIN_COMPLETE_MONTHS_SPREAD,
    "MIN_CUSTOMERS_CONCENTRATION": MIN_CUSTOMERS_CONCENTRATION,
    "MIN_REPEAT_CUSTOMERS_TIMING": MIN_REPEAT_CUSTOMERS_TIMING,
    "MIN_SKUS_LONG_TAIL": MIN_SKUS_LONG_TAIL,
    "MIN_CANCELLED_INVOICES_OUTLIER": MIN_CANCELLED_INVOICES_OUTLIER,
}

FIXED_CONSTANT_DESCRIPTIONS: dict[str, str] = {
    "FIXED_INTL_AOV_RATIO": "Trigger ratio for highest-revenue non-UK market AOV vs. UK AOV (R02).",
    "FIXED_AOV_SKEW_RATIO": "Trigger ratio for Mean AOV ÷ Median AOV (R03).",
    "FIXED_MONTHLY_SPREAD_RATIO": "Trigger ratio for peak ÷ trough complete-month revenue (R04).",
    "FIXED_CLASS_C_SKU_SHARE_PCT": "Trigger share (%) of active SKUs classified as Pareto Class C (R11).",
    "FIXED_CANCEL_TOP2_SHARE_PCT": "Trigger share (%) of 'C'-prefix cancelled value in Top 2 SKUs (R14).",
    "MIN_ORDERS_INTL_AOV": "Minimum orders required in both UK and compared non-UK market (R02).",
    "MIN_COMPLETE_MONTHS_SPREAD": "Minimum complete calendar months required for spread analysis (R04).",
    "MIN_CUSTOMERS_CONCENTRATION": "Minimum identified customers required for Top-10% share check (R05).",
    "MIN_REPEAT_CUSTOMERS_TIMING": "Minimum repeat customers required for 2nd-order timing stats (R08).",
    "MIN_SKUS_LONG_TAIL": "Minimum active SKUs required for Class C share check (R11).",
    "MIN_CANCELLED_INVOICES_OUTLIER": "Minimum 'C'-prefix cancelled invoices for Top-2 SKU check (R14).",
}

_NON_PRODUCT_CAVEAT = (
    "Non-product codes (e.g., POST, DOT, M, D, BANK CHARGES, AMAZONFEE) are currently included "
    "in the active filter scope and affect revenue, SKU, and/or cancellation metrics."
)
_WINDOW_TRUNCATED_CAVEAT = (
    "Cohort acquisition months reflect each customer's first observed purchase within the selected "
    "date window, not necessarily their true historical first purchase across the full dataset."
)
_HIST_REV_CAVEAT = HISTORICAL_REVENUE_DISCLOSURE
_CANCEL_CAVEAT = EXCLUSION_CANCELLATION_DISCLOSURE


# ---------------------------------------------------------------------------
# Public Dataclasses
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class InsightItem:
    """Single deterministic rule evaluation separating Observed Fact from Recommendation."""

    rule_id: str
    title: str
    category: InsightCategory
    status: InsightStatus
    is_positive: bool
    headline: str
    observed_fact: str
    recommended_action: str
    reason: str
    owner: str
    kpi_to_track: str
    formula: str
    observed_value: float | None
    threshold_value: float | None
    threshold_key: str | None
    unit: str
    caveats: tuple[str, ...] = ()
    skip_reason: str | None = None

    def __post_init__(self) -> None:
        if self.status not in VALID_INSIGHT_STATUSES:
            raise ValueError(f"Invalid insight status '{self.status}'.")
        if self.is_positive and self.status != "Info":
            raise ValueError("is_positive=True is permitted only when status='Info'.")


@dataclass(frozen=True)
class InsightReport:
    """Complete prioritized M8 insights output bundle for UI, tests, and exports."""

    items: tuple[InsightItem, ...]
    thresholds_used: dict[str, float]
    fixed_constants: dict[str, float | int]
    status_counts: dict[str, int]
    positive_info_count: int
    include_non_product: bool
    non_product_rows_present: int
    partial_months_present: tuple[str, ...]
    is_window_truncated: bool
    disclosures: tuple[str, ...]

    def to_dataframe(self, items: tuple[InsightItem, ...] | list[InsightItem] | None = None) -> pd.DataFrame:
        """Serialize insight items to a clean DataFrame suitable for UI tables and exports."""
        rows = [
            {
                "rule_id": item.rule_id,
                "status": item.status,
                "positive_highlight": item.is_positive,
                "category": item.category,
                "title": item.title,
                "headline": item.headline,
                "observed_fact": item.observed_fact,
                "recommended_action": item.recommended_action,
                "reason": item.reason,
                "owner": item.owner,
                "kpi_to_track": item.kpi_to_track,
                "formula": item.formula,
                "observed_value": item.observed_value,
                "threshold_value": item.threshold_value,
                "threshold_key": item.threshold_key or "",
                "unit": item.unit,
                "skip_reason": item.skip_reason or "",
                "caveats": " | ".join(item.caveats),
            }
            for item in (self.items if items is None else items)
        ]
        return pd.DataFrame(rows)

    def threshold_comparison_dataframe(self) -> pd.DataFrame:
        """Return rows strictly for the 7 user-adjustable threshold rules (R01, R05, R07, R09, R10, R13, R15)."""
        rows = []
        for item in self.items:
            if item.threshold_key is not None:
                rows.append(
                    {
                        "rule_id": item.rule_id,
                        "label": ADJUSTABLE_THRESHOLD_LABELS[item.threshold_key],
                        "threshold_key": item.threshold_key,
                        "observed_pct": item.observed_value,
                        "threshold_pct": item.threshold_value,
                        "status": item.status,
                        "skip_reason": item.skip_reason or "",
                    }
                )
        return pd.DataFrame(rows)

    def thresholds_used_dataframe(self) -> pd.DataFrame:
        """Return the 7 editable thresholds used in this evaluation."""
        return pd.DataFrame(
            [
                {
                    "threshold_key": k,
                    "label": ADJUSTABLE_THRESHOLD_LABELS[k],
                    "value": float(self.thresholds_used[k]),
                    "default_value": float(DEFAULT_INSIGHT_THRESHOLDS[k]),
                    "min_allowed": ADJUSTABLE_THRESHOLD_BOUNDS[k][0],
                    "max_allowed": ADJUSTABLE_THRESHOLD_BOUNDS[k][1],
                }
                for k in DEFAULT_INSIGHT_THRESHOLDS
            ]
        )

    def fixed_constants_dataframe(self) -> pd.DataFrame:
        """Return documented non-editable rule constants and minimum sample guards."""
        return pd.DataFrame(
            [
                {
                    "constant_name": k,
                    "value": v,
                    "description": FIXED_CONSTANT_DESCRIPTIONS[k],
                }
                for k, v in self.fixed_constants.items()
            ]
        )

    def filter_items(
        self,
        statuses: tuple[str, ...] | list[str] | set[str] | None = None,
        categories: tuple[str, ...] | list[str] | set[str] | None = None,
        positive_only: bool = False,
        keyword: str = "",
    ) -> tuple[InsightItem, ...]:
        """Filter insight items locally without altering top-level report summary counts."""
        kw = keyword.strip().lower()
        out: list[InsightItem] = []
        for item in self.items:
            if statuses is not None and item.status not in statuses:
                continue
            if categories is not None and item.category not in categories:
                continue
            if positive_only and not item.is_positive:
                continue
            if kw:
                haystack = " ".join(
                    (
                        item.rule_id,
                        item.title,
                        item.category,
                        item.headline,
                        item.observed_fact,
                        item.recommended_action,
                        item.owner,
                    )
                ).lower()
                if kw not in haystack:
                    continue
            out.append(item)
        return tuple(out)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _is_valid_number(value: Any) -> bool:
    if value is None or isinstance(value, bool):
        return False
    try:
        f = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(f)


def normalize_thresholds(overrides: Mapping[str, float] | None = None) -> dict[str, float]:
    """Return validated dict of strictly the 7 adjustable DEFAULT_INSIGHT_THRESHOLDS keys."""
    if set(DEFAULT_INSIGHT_THRESHOLDS.keys()) != set(ADJUSTABLE_THRESHOLD_BOUNDS.keys()):
        raise RuntimeError("ADJUSTABLE_THRESHOLD_BOUNDS is out of sync with DEFAULT_INSIGHT_THRESHOLDS.")

    resolved = {k: float(v) for k, v in DEFAULT_INSIGHT_THRESHOLDS.items()}
    if not overrides:
        return resolved

    unknown = set(overrides.keys()) - set(DEFAULT_INSIGHT_THRESHOLDS.keys())
    if unknown:
        raise ValueError(
            f"Unsupported insight threshold key(s): {sorted(unknown)}. "
            f"Only the 7 DEFAULT_INSIGHT_THRESHOLDS keys are adjustable."
        )

    for key, raw_val in overrides.items():
        if not _is_valid_number(raw_val):
            raise ValueError(f"Threshold '{key}' must be a finite numeric value.")
        val = float(raw_val)
        lo, hi = ADJUSTABLE_THRESHOLD_BOUNDS[key]
        if val < lo or val > hi:
            raise ValueError(f"Threshold '{key}' ({val}) must be within [{lo}, {hi}].")
        resolved[key] = val

    return resolved


def _skipped_item(
    rule_id: str,
    title: str,
    category: InsightCategory,
    formula: str,
    reason_text: str,
    owner: str,
    kpi_to_track: str,
    threshold_value: float | None = None,
    threshold_key: str | None = None,
    unit: str = "%",
    caveats: tuple[str, ...] = (),
) -> InsightItem:
    return InsightItem(
        rule_id=rule_id,
        title=title,
        category=category,
        status="Skipped",
        is_positive=False,
        headline=f"Rule skipped — {reason_text}",
        observed_fact=f"Not evaluated in the active filter scope: {reason_text}",
        recommended_action="Broaden the global date range, country selection, or filter scope if you need this check evaluated.",
        reason="Evaluating this rule on insufficient or single-category data would produce misleading signals.",
        owner=owner,
        kpi_to_track=kpi_to_track,
        formula=formula,
        observed_value=None,
        threshold_value=threshold_value,
        threshold_key=threshold_key,
        unit=unit,
        caveats=caveats,
        skip_reason=reason_text,
    )


def _with_np_caveat(base: tuple[str, ...], include_non_product: bool) -> tuple[str, ...]:
    if include_non_product:
        return base + (_NON_PRODUCT_CAVEAT,)
    return base


# ---------------------------------------------------------------------------
# Individual Rule Evaluators (R01–R16)
# ---------------------------------------------------------------------------
def _eval_r01_geo_concentration(
    country_df: pd.DataFrame,
    threshold: float,
    include_non_product: bool,
) -> InsightItem:
    formula = "100 × top_country_revenue / total_revenue"
    caveats = _with_np_caveat((), include_non_product)
    if country_df.empty or float(country_df["revenue"].sum()) <= 0:
        return _skipped_item(
            "R01_GEO_CONCENTRATION",
            "Geographic Concentration",
            "Market & Revenue",
            formula,
            "No positive country revenue in active scope.",
            "Commercial / Operations",
            "Non-UK revenue share & repeat rate by country",
            threshold_value=threshold,
            threshold_key="country_concentration_pct",
            caveats=caveats,
        )
    if len(country_df) < 2:
        return _skipped_item(
            "R01_GEO_CONCENTRATION",
            "Geographic Concentration",
            "Market & Revenue",
            formula,
            "Only 1 country is present in the active filter scope; concentration requires at least 2 countries.",
            "Commercial / Operations",
            "Non-UK revenue share & repeat rate by country",
            threshold_value=threshold,
            threshold_key="country_concentration_pct",
            caveats=caveats,
        )

    ranked = country_df.sort_values(["revenue", "country"], ascending=[False, True]).reset_index(drop=True)
    if not all(_is_valid_number(v) for v in ranked["revenue"]):
        return _skipped_item(
            "R01_GEO_CONCENTRATION",
            "Geographic Concentration",
            "Market & Revenue",
            formula,
            "Country revenue contains missing or non-finite values.",
            "Commercial / Operations",
            "Non-UK revenue share & repeat rate by country",
            threshold_value=threshold,
            threshold_key="country_concentration_pct",
            caveats=caveats,
        )

    top = ranked.iloc[0]
    top_country = str(top["country"])
    top_rev = float(top["revenue"])
    total_rev = float(ranked["revenue"].sum())
    if not (_is_valid_number(top_rev) and _is_valid_number(total_rev) and total_rev > 0):
        return _skipped_item(
            "R01_GEO_CONCENTRATION",
            "Geographic Concentration",
            "Market & Revenue",
            formula,
            "Total country revenue is zero or non-finite.",
            "Commercial / Operations",
            "Non-UK revenue share & repeat rate by country",
            threshold_value=threshold,
            threshold_key="country_concentration_pct",
            caveats=caveats,
        )

    # Always derive shares directly from revenue so stale/rounded revenue_share_pct cannot drift
    share_pct = 100.0 * top_rev / total_rev
    top5_share = 100.0 * float(ranked.head(5)["revenue"].sum()) / total_rev
    status: InsightStatus = "Warning" if share_pct >= threshold else "Healthy"
    if status == "Warning":
        headline = f"{top_country} accounts for {format_pct(share_pct, 2)} of revenue (≥ {format_pct(threshold, 1)} threshold)"
        action = (
            "Review fulfillment SLAs, shipping terms, and assortment demand in the next largest markets "
            "to assess options for reducing single-country dependence."
        )
        reason = f"A single market contributes at or above {format_pct(threshold, 1)} of observed revenue, increasing exposure to local demand or regulatory shifts."
    else:
        headline = f"{top_country} accounts for {format_pct(share_pct, 2)} of revenue (< {format_pct(threshold, 1)} threshold)"
        action = "Continue tracking country-level revenue share alongside repeat rates across active markets."
        reason = f"No single country meets or exceeds the {format_pct(threshold, 1)} concentration threshold."

    return InsightItem(
        rule_id="R01_GEO_CONCENTRATION",
        title="Geographic Concentration",
        category="Market & Revenue",
        status=status,
        is_positive=False,
        headline=headline,
        observed_fact=(
            f"{top_country} contributes {format_pct(share_pct, 2)} ({format_currency(top_rev, compact=True)} "
            f"of {format_currency(total_rev, compact=True)}) across {len(ranked)} active countries. "
            f"Top {min(5, len(ranked))} countries combined account for {format_pct(top5_share, 2)}."
        ),
        recommended_action=action,
        reason=reason,
        owner="Commercial / Operations",
        kpi_to_track="Top-country and non-UK revenue share (%)",
        formula=formula,
        observed_value=share_pct,
        threshold_value=threshold,
        threshold_key="country_concentration_pct",
        unit="%",
        caveats=caveats,
    )


def _eval_r02_intl_aov_gap(
    country_df: pd.DataFrame,
    include_non_product: bool,
) -> InsightItem:
    formula = "top_non_uk_market_aov / uk_aov"
    caveats = _with_np_caveat((), include_non_product)
    if country_df.empty:
        return _skipped_item(
            "R02_INTL_AOV_GAP",
            "International vs. UK AOV Gap",
            "Market & Revenue",
            formula,
            "No country rows available in active scope.",
            "Sales / Analytics",
            "Order frequency and AOV by country",
            threshold_value=FIXED_INTL_AOV_RATIO,
            unit="x",
            caveats=caveats,
        )

    uk_rows = country_df.loc[country_df["country"] == "United Kingdom"]
    non_uk_rows = country_df.loc[country_df["country"] != "United Kingdom"].sort_values(
        ["revenue", "country"], ascending=[False, True]
    )
    if uk_rows.empty or non_uk_rows.empty:
        return _skipped_item(
            "R02_INTL_AOV_GAP",
            "International vs. UK AOV Gap",
            "Market & Revenue",
            formula,
            "Requires both United Kingdom and at least one non-UK country in active scope.",
            "Sales / Analytics",
            "Order frequency and AOV by country",
            threshold_value=FIXED_INTL_AOV_RATIO,
            unit="x",
            caveats=caveats,
        )

    uk_row = uk_rows.iloc[0]
    top_intl = non_uk_rows.iloc[0]
    uk_orders = int(uk_row["orders"])
    intl_orders = int(top_intl["orders"])
    if uk_orders < MIN_ORDERS_INTL_AOV or intl_orders < MIN_ORDERS_INTL_AOV:
        return _skipped_item(
            "R02_INTL_AOV_GAP",
            "International vs. UK AOV Gap",
            "Market & Revenue",
            formula,
            f"Sample-size guard: requires ≥ {MIN_ORDERS_INTL_AOV} orders in both UK ({uk_orders}) and {top_intl['country']} ({intl_orders}).",
            "Sales / Analytics",
            "Order frequency and AOV by country",
            threshold_value=FIXED_INTL_AOV_RATIO,
            unit="x",
            caveats=caveats,
        )

    uk_aov = float(uk_row["avg_order_value"])
    intl_aov = float(top_intl["avg_order_value"])
    if not (_is_valid_number(uk_aov) and uk_aov > 0 and _is_valid_number(intl_aov)):
        return _skipped_item(
            "R02_INTL_AOV_GAP",
            "International vs. UK AOV Gap",
            "Market & Revenue",
            formula,
            "UK AOV is zero or non-finite; ratio cannot be computed.",
            "Sales / Analytics",
            "Order frequency and AOV by country",
            threshold_value=FIXED_INTL_AOV_RATIO,
            unit="x",
            caveats=caveats,
        )

    ratio = intl_aov / uk_aov
    intl_name = str(top_intl["country"])
    second_note = ""
    if len(non_uk_rows) >= 2:
        sec = non_uk_rows.iloc[1]
        if int(sec["orders"]) >= MIN_ORDERS_INTL_AOV and _is_valid_number(sec["avg_order_value"]):
            sec_aov = float(sec["avg_order_value"])
            second_note = f" Next largest non-UK market ({sec['country']}): {format_currency(sec_aov)} ({sec_aov / uk_aov:.2f}x UK)."

    status: InsightStatus = "Info" if ratio >= FIXED_INTL_AOV_RATIO else "Healthy"
    if status == "Info":
        headline = f"{intl_name} AOV is {ratio:.2f}x UK AOV (≥ {FIXED_INTL_AOV_RATIO:.1f}x fixed trigger)"
        action = (
            "Verify via Page 5 (top_customer_per_country) whether this elevated basket size stems from "
            "a small number of high-volume accounts, and assess whether separate account reporting is warranted."
        )
        reason = "A large AOV gap between top international and UK orders may indicate different buyer mix or order sizes."
    else:
        headline = f"{intl_name} AOV is {ratio:.2f}x UK AOV (< {FIXED_INTL_AOV_RATIO:.1f}x fixed trigger)"
        action = "Continue monitoring AOV across UK and top non-UK markets together with order counts."
        reason = f"Observed international-to-UK AOV ratio is below the {FIXED_INTL_AOV_RATIO:.1f}x fixed trigger."

    return InsightItem(
        rule_id="R02_INTL_AOV_GAP",
        title="International vs. UK AOV Gap",
        category="Market & Revenue",
        status=status,
        is_positive=False,
        headline=headline,
        observed_fact=(
            f"Highest-revenue non-UK market ({intl_name}) has mean AOV {format_currency(intl_aov)} "
            f"({format_int(intl_orders)} orders) vs. UK mean AOV {format_currency(uk_aov)} "
            f"({format_int(uk_orders)} orders), ratio {ratio:.2f}x.{second_note}"
        ),
        recommended_action=action,
        reason=reason,
        owner="Sales / Analytics",
        kpi_to_track="Order frequency and AOV by country",
        formula=formula,
        observed_value=ratio,
        threshold_value=FIXED_INTL_AOV_RATIO,
        threshold_key=None,
        unit="x",
        caveats=caveats,
    )


def _eval_r03_aov_skew(
    kpis: ExecutiveKPIs,
    include_non_product: bool,
) -> InsightItem:
    formula = "mean_order_value / median_order_value"
    caveats = _with_np_caveat((), include_non_product)
    if (
        kpis.total_orders == 0
        or not _is_valid_number(kpis.median_order_value)
        or kpis.median_order_value <= 0
        or not _is_valid_number(kpis.mean_order_value)
    ):
        return _skipped_item(
            "R03_AOV_WHOLESALE_SKEW",
            "Order-Value Skew (Mean vs. Median)",
            "Market & Revenue",
            formula,
            "No valid positive median order value in active scope.",
            "Analytics",
            "Mean vs. median AOV ratio and IQR",
            threshold_value=FIXED_AOV_SKEW_RATIO,
            unit="x",
            caveats=caveats,
        )

    ratio = float(kpis.mean_order_value) / float(kpis.median_order_value)
    status: InsightStatus = "Info" if ratio >= FIXED_AOV_SKEW_RATIO else "Healthy"
    if status == "Info":
        headline = f"Mean AOV is {ratio:.2f}x median AOV (≥ {FIXED_AOV_SKEW_RATIO:.1f}x fixed trigger)"
        action = (
            "Report median and IQR alongside mean AOV in recurring business reviews so large outlier "
            "orders do not obscure typical basket size."
        )
        reason = "Right-skewed order values pull the arithmetic mean well above the typical (median) order."
    else:
        headline = f"Mean AOV is {ratio:.2f}x median AOV (< {FIXED_AOV_SKEW_RATIO:.1f}x fixed trigger)"
        action = "Continue reporting mean alongside median and IQR for distribution transparency."
        reason = f"Mean-to-median gap is below the {FIXED_AOV_SKEW_RATIO:.1f}x fixed skew trigger."

    return InsightItem(
        rule_id="R03_AOV_WHOLESALE_SKEW",
        title="Order-Value Skew (Mean vs. Median)",
        category="Market & Revenue",
        status=status,
        is_positive=False,
        headline=headline,
        observed_fact=(
            f"Across {format_int(kpis.total_orders)} distinct orders, mean AOV is "
            f"{format_currency(kpis.mean_order_value)} vs. median AOV {format_currency(kpis.median_order_value)} "
            f"(IQR {format_currency(kpis.order_value_iqr)}, ratio {ratio:.2f}x)."
        ),
        recommended_action=action,
        reason=reason,
        owner="Analytics",
        kpi_to_track="Mean AOV, median AOV, and IQR",
        formula=formula,
        observed_value=ratio,
        threshold_value=FIXED_AOV_SKEW_RATIO,
        threshold_key=None,
        unit="x",
        caveats=caveats,
    )


def _eval_r04_monthly_revenue_spread(
    monthly_df: pd.DataFrame,
    peak_month: dict[str, Any] | None,
    trough_month: dict[str, Any] | None,
    include_non_product: bool,
) -> InsightItem:
    formula = "peak_complete_month_revenue / trough_complete_month_revenue"
    base_caveat = (
        "No seasonality is claimed from approximately one year of observations; recurring "
        "seasonality requires multiple full years of comparable data.",
    )
    caveats = _with_np_caveat(base_caveat, include_non_product)

    complete = monthly_df.loc[monthly_df["is_partial_month"] == 0] if not monthly_df.empty else pd.DataFrame()
    n_complete = int(len(complete))
    if n_complete < MIN_COMPLETE_MONTHS_SPREAD or peak_month is None or trough_month is None:
        return _skipped_item(
            "R04_MONTHLY_REVENUE_SPREAD",
            "Monthly Revenue Spread",
            "Market & Revenue",
            formula,
            f"Requires ≥ {MIN_COMPLETE_MONTHS_SPREAD} complete calendar months (found {n_complete}).",
            "Finance / Analytics",
            "Complete-month revenue index across multiple years",
            threshold_value=FIXED_MONTHLY_SPREAD_RATIO,
            unit="x",
            caveats=caveats,
        )

    if (
        not isinstance(peak_month, Mapping)
        or not isinstance(trough_month, Mapping)
        or "invoice_month" not in peak_month
        or "revenue" not in peak_month
        or "invoice_month" not in trough_month
        or "revenue" not in trough_month
    ):
        return _skipped_item(
            "R04_MONTHLY_REVENUE_SPREAD",
            "Monthly Revenue Spread",
            "Market & Revenue",
            formula,
            "Supplied peak/trough month data is missing required fields.",
            "Finance / Analytics",
            "Complete-month revenue index across multiple years",
            threshold_value=FIXED_MONTHLY_SPREAD_RATIO,
            unit="x",
            caveats=caveats,
        )

    complete_months = set(complete["invoice_month"].astype(str).tolist())
    peak_label = str(peak_month["invoice_month"])
    trough_label = str(trough_month["invoice_month"])
    if peak_label not in complete_months or trough_label not in complete_months:
        return _skipped_item(
            "R04_MONTHLY_REVENUE_SPREAD",
            "Monthly Revenue Spread",
            "Market & Revenue",
            formula,
            "Supplied peak or trough month does not belong to the complete-month dataset.",
            "Finance / Analytics",
            "Complete-month revenue index across multiple years",
            threshold_value=FIXED_MONTHLY_SPREAD_RATIO,
            unit="x",
            caveats=caveats,
        )

    raw_peak_rev = peak_month["revenue"]
    raw_trough_rev = trough_month["revenue"]
    if not (_is_valid_number(raw_peak_rev) and _is_valid_number(raw_trough_rev) and float(raw_trough_rev) > 0):
        return _skipped_item(
            "R04_MONTHLY_REVENUE_SPREAD",
            "Monthly Revenue Spread",
            "Market & Revenue",
            formula,
            "Trough complete-month revenue is zero or non-finite; spread ratio cannot be computed.",
            "Finance / Analytics",
            "Complete-month revenue index across multiple years",
            threshold_value=FIXED_MONTHLY_SPREAD_RATIO,
            unit="x",
            caveats=caveats,
        )

    peak_rev = float(raw_peak_rev)
    trough_rev = float(raw_trough_rev)
    if peak_rev < trough_rev:
        return _skipped_item(
            "R04_MONTHLY_REVENUE_SPREAD",
            "Monthly Revenue Spread",
            "Market & Revenue",
            formula,
            "Supplied peak month revenue is lower than trough month revenue.",
            "Finance / Analytics",
            "Complete-month revenue index across multiple years",
            threshold_value=FIXED_MONTHLY_SPREAD_RATIO,
            unit="x",
            caveats=caveats,
        )

    ratio = peak_rev / trough_rev
    mom_valid = complete.loc[complete["mom_growth_pct"].map(_is_valid_number)]
    mom_note = ""
    if not mom_valid.empty:
        mom_vals = mom_valid["mom_growth_pct"].astype(float)
        best_idx = mom_vals.idxmax()
        worst_idx = mom_vals.idxmin()
        best_m = str(mom_valid.loc[best_idx, "invoice_month"])
        best_v = float(mom_vals.loc[best_idx])
        worst_m = str(mom_valid.loc[worst_idx, "invoice_month"])
        worst_v = float(mom_vals.loc[worst_idx])
        mom_note = (
            f" Largest complete-month MoM increase: {best_m} ({format_pct(best_v, 1, signed=True)}); "
            f"largest decline: {worst_m} ({format_pct(worst_v, 1, signed=True)})."
        )

    status: InsightStatus = "Info" if ratio >= FIXED_MONTHLY_SPREAD_RATIO else "Healthy"
    if status == "Info":
        headline = f"Peak complete month is {ratio:.2f}x trough complete month (≥ {FIXED_MONTHLY_SPREAD_RATIO:.1f}x fixed trigger)"
        action = (
            "Continue tracking complete-month revenue over multiple years before concluding recurring "
            "seasonality, and review non-dataset business events around the observed peak and trough months."
        )
        reason = "Large single-year swings are observed facts that warrant historical context rather than seasonal assumptions."
    else:
        headline = f"Peak complete month is {ratio:.2f}x trough complete month (< {FIXED_MONTHLY_SPREAD_RATIO:.1f}x fixed trigger)"
        action = "Continue monitoring complete calendar months and exclude partial periods from comparisons."
        reason = f"Observed complete-month spread is below the {FIXED_MONTHLY_SPREAD_RATIO:.1f}x fixed trigger."

    return InsightItem(
        rule_id="R04_MONTHLY_REVENUE_SPREAD",
        title="Monthly Revenue Spread",
        category="Market & Revenue",
        status=status,
        is_positive=False,
        headline=headline,
        observed_fact=(
            f"Across {n_complete} complete calendar months (incomplete months excluded), "
            f"peak was {peak_month['invoice_month']} ({format_currency(peak_rev, compact=True)}) "
            f"and trough was {trough_month['invoice_month']} ({format_currency(trough_rev, compact=True)}), "
            f"a {ratio:.2f}x spread.{mom_note}"
        ),
        recommended_action=action,
        reason=reason,
        owner="Finance / Analytics",
        kpi_to_track="Complete-month revenue spread & multi-year monthly index",
        formula=formula,
        observed_value=ratio,
        threshold_value=FIXED_MONTHLY_SPREAD_RATIO,
        threshold_key=None,
        unit="x",
        caveats=caveats,
    )


def _eval_r05_customer_concentration(
    rfm_res: RFMResult,
    threshold: float,
    include_non_product: bool = False,
) -> InsightItem:
    formula = "100 × sum(top 10% customers' observed revenue) / sum(all identified customers' observed revenue)"
    caveats = _with_np_caveat((_HIST_REV_CAVEAT,), include_non_product)
    n_cust = int(rfm_res.identified_customer_count)
    if n_cust == 0 or rfm_res.rfm_table.empty:
        return _skipped_item(
            "R05_CUSTOMER_CONCENTRATION",
            "Top-10% Customer Revenue Share",
            "Customers & Retention",
            formula,
            "No identified customers in active scope (guest rows are excluded from RFM).",
            "CRM / Account Management",
            "Top-decile customer retention and recency trend",
            threshold_value=threshold,
            threshold_key="top_customer_pareto_pct",
            caveats=caveats,
        )
    if n_cust < MIN_CUSTOMERS_CONCENTRATION:
        return _skipped_item(
            "R05_CUSTOMER_CONCENTRATION",
            "Top-10% Customer Revenue Share",
            "Customers & Retention",
            formula,
            f"Sample-size guard: requires ≥ {MIN_CUSTOMERS_CONCENTRATION} identified customers (found {n_cust}).",
            "CRM / Account Management",
            "Top-decile customer retention and recency trend",
            threshold_value=threshold,
            threshold_key="top_customer_pareto_pct",
            caveats=caveats,
        )

    rfm_sorted = rfm_res.rfm_table.sort_values(
        ["monetary_value", "customer_id"], ascending=[False, True]
    )
    total_ident_rev = float(rfm_sorted["monetary_value"].sum())
    if not _is_valid_number(total_ident_rev) or total_ident_rev <= 0:
        return _skipped_item(
            "R05_CUSTOMER_CONCENTRATION",
            "Top-10% Customer Revenue Share",
            "Customers & Retention",
            formula,
            "Identified customer revenue is zero or non-finite.",
            "CRM / Account Management",
            "Top-decile customer retention and recency trend",
            threshold_value=threshold,
            threshold_key="top_customer_pareto_pct",
            caveats=caveats,
        )

    top10_n = max(1, int(n_cust * 0.10))
    top20_n = max(1, int(n_cust * 0.20))
    top10_rev = float(rfm_sorted.head(top10_n)["monetary_value"].sum())
    top20_rev = float(rfm_sorted.head(top20_n)["monetary_value"].sum())
    share_pct = 100.0 * top10_rev / total_ident_rev
    top20_pct = 100.0 * top20_rev / total_ident_rev

    champ_row = rfm_res.segment_summary.loc[rfm_res.segment_summary["segment"] == "Champions"]
    champ_note = ""
    if not champ_row.empty:
        c_cnt = int(champ_row["customer_count"].iloc[0])
        c_cust_pct = float(champ_row["customer_share_pct"].iloc[0])
        c_rev_pct = float(champ_row["revenue_share_pct"].iloc[0])
        champ_note = (
            f" Champions segment ({format_int(c_cnt)} customers / {format_pct(c_cust_pct, 1)}) "
            f"represents {format_pct(c_rev_pct, 2)} of identified historical revenue."
        )

    status: InsightStatus = "Warning" if share_pct >= threshold else "Healthy"
    if status == "Warning":
        headline = f"Top 10% of customers account for {format_pct(share_pct, 2)} of revenue (≥ {format_pct(threshold, 1)} threshold)"
        action = (
            "Monitor recency and order cadence for top-decile accounts and Champions on Page 2 "
            "to identify early disengagement risk."
        )
        reason = "A concentrated portion of observed historical revenue rests with the top decile of identified buyers."
    else:
        headline = f"Top 10% of customers account for {format_pct(share_pct, 2)} of revenue (< {format_pct(threshold, 1)} threshold)"
        action = "Continue monitoring top-decile share and segment stability across refresh cycles."
        reason = f"Top-decile revenue share is below the {format_pct(threshold, 1)} concentration threshold."

    return InsightItem(
        rule_id="R05_CUSTOMER_CONCENTRATION",
        title="Top-10% Customer Revenue Share",
        category="Customers & Retention",
        status=status,
        is_positive=False,
        headline=headline,
        observed_fact=(
            f"Top {format_int(top10_n)} of {format_int(n_cust)} identified customers (10%) generate "
            f"{format_pct(share_pct, 2)} ({format_currency(top10_rev, compact=True)} of "
            f"{format_currency(total_ident_rev, compact=True)}) of observed historical revenue; "
            f"top 20% ({format_int(top20_n)}) generate {format_pct(top20_pct, 2)}.{champ_note}"
        ),
        recommended_action=action,
        reason=reason,
        owner="CRM / Account Management",
        kpi_to_track="Top-decile customer retention and average recency",
        formula=formula,
        observed_value=share_pct,
        threshold_value=threshold,
        threshold_key="top_customer_pareto_pct",
        unit="%",
        caveats=caveats,
    )


def _eval_r06_repeat_engine(
    rfm_res: RFMResult,
    include_non_product: bool = False,
) -> InsightItem:
    formula = "100 × repeat_customer_revenue / total_identified_revenue"
    caveats = _with_np_caveat((_HIST_REV_CAVEAT,), include_non_product)
    rep_df = rfm_res.repeat_vs_onetime
    if rfm_res.identified_customer_count == 0 or rep_df.empty:
        return _skipped_item(
            "R06_REPEAT_ENGINE",
            "Repeat vs. One-Time Revenue Contribution",
            "Customers & Retention",
            formula,
            "No identified customers in active scope (guest rows are excluded).",
            "CRM / Growth",
            "Repeat buyer share (%) and repeat revenue share (%)",
            caveats=caveats,
        )

    rep_row = rep_df.loc[rep_df["customer_type"] == "Repeat Customers"]
    one_row = rep_df.loc[rep_df["customer_type"] == "One-Time Customers"]
    if rep_row.empty or one_row.empty:
        return _skipped_item(
            "R06_REPEAT_ENGINE",
            "Repeat vs. One-Time Revenue Contribution",
            "Customers & Retention",
            formula,
            "Repeat vs. one-time breakdown is incomplete in active scope.",
            "CRM / Growth",
            "Repeat buyer share (%) and repeat revenue share (%)",
            caveats=caveats,
        )

    rep_cnt = int(rep_row["customer_count"].iloc[0])
    rep_cust_pct = float(rep_row["customer_share_pct"].iloc[0])
    rep_rev_pct = float(rep_row["revenue_share_pct"].iloc[0])
    one_cnt = int(one_row["customer_count"].iloc[0])
    one_cust_pct = float(one_row["customer_share_pct"].iloc[0])
    one_rev_pct = float(one_row["revenue_share_pct"].iloc[0])

    if not (_is_valid_number(rep_rev_pct) and _is_valid_number(rep_cust_pct)):
        return _skipped_item(
            "R06_REPEAT_ENGINE",
            "Repeat vs. One-Time Revenue Contribution",
            "Customers & Retention",
            formula,
            "Repeat buyer share is missing or non-finite.",
            "CRM / Growth",
            "Repeat buyer share (%) and repeat revenue share (%)",
            caveats=caveats,
        )

    is_pos = rep_cnt > 0 and rep_rev_pct >= rep_cust_pct
    headline = (
        f"Repeat buyers ({format_pct(rep_cust_pct, 2)} of customers) generate "
        f"{format_pct(rep_rev_pct, 2)} of identified revenue"
    )
    return InsightItem(
        rule_id="R06_REPEAT_ENGINE",
        title="Repeat vs. One-Time Revenue Contribution",
        category="Customers & Retention",
        status="Info",
        is_positive=is_pos,
        headline=headline,
        observed_fact=(
            f"Repeat customers (2+ distinct orders): {format_int(rep_cnt)} ({format_pct(rep_cust_pct, 2)} of identified base) "
            f"generating {format_pct(rep_rev_pct, 2)} of observed historical revenue. "
            f"One-time customers: {format_int(one_cnt)} ({format_pct(one_cust_pct, 2)}) "
            f"generating {format_pct(one_rev_pct, 2)}."
        ),
        recommended_action=(
            "Maintain retention monitoring for repeat buyers while evaluating structured post-purchase "
            "follow-ups for recent one-time buyers."
        ),
        reason="Comparing customer share against revenue share clarifies how strongly observed revenue depends on repeat ordering.",
        owner="CRM / Growth",
        kpi_to_track="Repeat customer share (%) and repeat revenue share (%)",
        formula=formula,
        observed_value=rep_rev_pct,
        threshold_value=None,
        threshold_key=None,
        unit="%",
        caveats=caveats,
    )


def _eval_r07_m1_retention(
    cohort_res: CohortAnalysisResult,
    threshold: float,
    include_non_product: bool = False,
) -> InsightItem:
    formula = "100 × sum(active_at_M1 in complete eligible cohorts) / sum(cohort_size of those cohorts)"
    caveats_list = [_HIST_REV_CAVEAT]
    if cohort_res.is_window_truncated:
        caveats_list.append(_WINDOW_TRUNCATED_CAVEAT)
    caveats = _with_np_caveat(tuple(caveats_list), include_non_product)

    ck = cohort_res.summary_kpis
    m1_cnt = int(ck.get("m1_eligible_cohort_count") or 0)
    m1_pct = ck.get("m1_weighted_retention_pct")
    if m1_cnt == 0 or not _is_valid_number(m1_pct):
        return _skipped_item(
            "R07_M1_RETENTION",
            "Weighted Month-1 Cohort Retention",
            "Customers & Retention",
            formula,
            "No complete cohorts are eligible for Month-1 retention in the active window.",
            "Growth / CRM",
            "Complete-cohort weighted M1 and M3 retention (%)",
            threshold_value=threshold,
            threshold_key="m1_retention_warning_pct",
            caveats=caveats,
        )

    m1_val = float(m1_pct)
    m1_act = int(ck.get("m1_eligible_active") or 0)
    m1_den = int(ck.get("m1_eligible_cohort_size_sum") or 0)

    context_parts: list[str] = []
    m3_cnt = int(ck.get("m3_eligible_cohort_count") or 0)
    m3_pct = ck.get("m3_weighted_retention_pct")
    if m3_cnt > 0 and _is_valid_number(m3_pct):
        context_parts.append(f"M3 weighted retention: {format_pct(float(m3_pct), 2)} across {m3_cnt} complete cohorts")
    best_c = ck.get("best_m1_complete_cohort")
    best_p = ck.get("best_m1_complete_retention_pct")
    if best_c is not None and _is_valid_number(best_p):
        context_parts.append(f"best complete M1 cohort: {best_c} ({format_pct(float(best_p), 2)})")
    context_txt = f" Context: {'; '.join(context_parts)}." if context_parts else ""

    status: InsightStatus = "Warning" if m1_val < threshold else "Healthy"
    if status == "Warning":
        headline = f"Weighted M1 retention is {format_pct(m1_val, 2)} (< {format_pct(threshold, 1)} warning threshold)"
        action = (
            "Review onboarding and post-purchase follow-ups for newly acquired customers, and compare "
            "higher- vs. lower-retaining complete cohorts on Page 4."
        )
        reason = f"Less than {format_pct(threshold, 1)} of customers in complete eligible cohorts returned in Month 1."
    else:
        headline = f"Weighted M1 retention is {format_pct(m1_val, 2)} (≥ {format_pct(threshold, 1)} warning threshold)"
        action = "Continue monitoring M1 and M3 weighted retention across future complete cohorts."
        reason = f"Weighted M1 retention meets or exceeds the {format_pct(threshold, 1)} warning threshold."

    return InsightItem(
        rule_id="R07_M1_RETENTION",
        title="Weighted Month-1 Cohort Retention",
        category="Customers & Retention",
        status=status,
        is_positive=False,
        headline=headline,
        observed_fact=(
            f"Weighted M1 retention across {m1_cnt} complete eligible cohorts is {format_pct(m1_val, 2)} "
            f"({format_int(m1_act)} / {format_int(m1_den)} customers).{context_txt}"
        ),
        recommended_action=action,
        reason=reason,
        owner="Growth / CRM",
        kpi_to_track="Complete-cohort weighted M1 and M3 retention (%)",
        formula=formula,
        observed_value=m1_val,
        threshold_value=threshold,
        threshold_key="m1_retention_warning_pct",
        unit="%",
        caveats=caveats,
    )


def _eval_r08_second_purchase_timing(
    cohort_res: CohortAnalysisResult,
    include_non_product: bool = False,
) -> InsightItem:
    formula = "calendar_days(first_distinct_order, second_distinct_order) for repeat customers"
    caveats_list = ["Excludes one-time customers with only 1 observed distinct order."]
    if cohort_res.is_window_truncated:
        caveats_list.append(_WINDOW_TRUNCATED_CAVEAT)
    caveats = _with_np_caveat(tuple(caveats_list), include_non_product)

    ck = cohort_res.summary_kpis
    rep_cnt = int(ck.get("repeat_customers_count") or 0)
    med_days = ck.get("median_days_to_second")
    if rep_cnt < MIN_REPEAT_CUSTOMERS_TIMING or not _is_valid_number(med_days):
        return _skipped_item(
            "R08_SECOND_PURCHASE_TIMING",
            "Time to Second Distinct Order",
            "Customers & Retention",
            formula,
            f"Sample-size guard: requires ≥ {MIN_REPEAT_CUSTOMERS_TIMING} repeat customers (found {rep_cnt}).",
            "CRM",
            "Median days to 2nd order and repeat conversion rate",
            unit="days",
            caveats=caveats,
        )

    med_val = float(med_days)
    mean_val = float(ck.get("mean_days_to_second")) if _is_valid_number(ck.get("mean_days_to_second")) else None
    p75_val = float(ck.get("p75_days_to_second")) if _is_valid_number(ck.get("p75_days_to_second")) else None
    same_day = int(ck.get("same_day_repeat_count") or 0)
    excl_one_time = int(ck.get("excluded_one_time_count") or 0)

    detail_parts = []
    if p75_val is not None:
        detail_parts.append(f"p75 = {format_days(p75_val, 0)}")
    if mean_val is not None:
        detail_parts.append(f"mean = {format_days(mean_val, 1)}")
    detail_parts.append(f"same-day repeat (0 d) = {format_int(same_day)}")

    return InsightItem(
        rule_id="R08_SECOND_PURCHASE_TIMING",
        title="Time to Second Distinct Order",
        category="Customers & Retention",
        status="Info",
        is_positive=False,
        headline=f"Median gap to second distinct order is {format_days(med_val, 0)}",
        observed_fact=(
            f"Across {format_int(rep_cnt)} repeat customers ({format_int(excl_one_time)} one-time customers excluded), "
            f"median gap from 1st to 2nd distinct order is {format_days(med_val, 0)} "
            f"({'; '.join(detail_parts)})."
        ),
        recommended_action=(
            f"Use the {format_days(med_val, 0)} median"
            + (f" and {format_days(p75_val, 0)} 75th percentile" if p75_val is not None else "")
            + " as empirical reference points when testing timed follow-up windows for first-time buyers."
        ),
        reason="Timing follow-ups around observed repeat-purchase intervals avoids relying on arbitrary outreach delays.",
        owner="CRM",
        kpi_to_track="Median days to 2nd order and first-to-second conversion rate",
        formula=formula,
        observed_value=med_val,
        threshold_value=None,
        threshold_key=None,
        unit="days",
        caveats=caveats,
    )


def _eval_r09_at_risk_revenue(
    rfm_res: RFMResult,
    threshold: float,
    include_non_product: bool = False,
) -> InsightItem:
    formula = "100 × at_risk_segment_revenue / total_identified_revenue"
    caveats = _with_np_caveat((_HIST_REV_CAVEAT,), include_non_product)
    seg_df = rfm_res.segment_summary
    if rfm_res.identified_customer_count == 0 or seg_df.empty:
        return _skipped_item(
            "R09_AT_RISK_REVENUE",
            "At Risk Segment Revenue Share",
            "Customers & Retention",
            formula,
            "No identified customers in active scope (guest rows are excluded from RFM).",
            "CRM",
            "At Risk segment revenue share (%) and reactivated customer count",
            threshold_value=threshold,
            threshold_key="at_risk_revenue_warning_pct",
            caveats=caveats,
        )

    at_risk_row = seg_df.loc[seg_df["segment"] == "At Risk"]
    lost_row = seg_df.loc[seg_df["segment"] == "Lost Customers"]
    if at_risk_row.empty:
        return _skipped_item(
            "R09_AT_RISK_REVENUE",
            "At Risk Segment Revenue Share",
            "Customers & Retention",
            formula,
            "At Risk segment row missing from RFM summary.",
            "CRM",
            "At Risk segment revenue share (%) and reactivated customer count",
            threshold_value=threshold,
            threshold_key="at_risk_revenue_warning_pct",
            caveats=caveats,
        )

    raw_ar_cnt = at_risk_row["customer_count"].iloc[0]
    raw_ar_cust_pct = at_risk_row["customer_share_pct"].iloc[0]
    raw_ar_rev_pct = at_risk_row["revenue_share_pct"].iloc[0]
    if not (
        _is_valid_number(raw_ar_cnt)
        and _is_valid_number(raw_ar_cust_pct)
        and _is_valid_number(raw_ar_rev_pct)
    ):
        return _skipped_item(
            "R09_AT_RISK_REVENUE",
            "At Risk Segment Revenue Share",
            "Customers & Retention",
            formula,
            "At Risk segment metrics contain missing or non-finite values.",
            "CRM",
            "At Risk segment revenue share (%) and reactivated customer count",
            threshold_value=threshold,
            threshold_key="at_risk_revenue_warning_pct",
            caveats=caveats,
        )
    ar_cnt = int(raw_ar_cnt)
    ar_cust_pct = float(raw_ar_cust_pct)
    ar_rev_pct = float(raw_ar_rev_pct)

    combined_note = ""
    if not lost_row.empty:
        raw_lost_cnt = lost_row["customer_count"].iloc[0]
        raw_lost_cust_pct = lost_row["customer_share_pct"].iloc[0]
        raw_lost_rev_pct = lost_row["revenue_share_pct"].iloc[0]
        if (
            _is_valid_number(raw_lost_cnt)
            and _is_valid_number(raw_lost_cust_pct)
            and _is_valid_number(raw_lost_rev_pct)
        ):
            lost_cnt = int(raw_lost_cnt)
            lost_cust_pct = float(raw_lost_cust_pct)
            lost_rev_pct = float(raw_lost_rev_pct)
            combined_note = (
                f" Context only (not tested against threshold): At Risk + Lost Customers combined = "
                f"{format_pct(ar_rev_pct + lost_rev_pct, 2)} of revenue across "
                f"{format_int(ar_cnt + lost_cnt)} customers ({format_pct(ar_cust_pct + lost_cust_pct, 2)})."
            )

    status: InsightStatus = "Warning" if ar_rev_pct >= threshold else "Healthy"
    if status == "Warning":
        headline = f"At Risk segment represents {format_pct(ar_rev_pct, 2)} of revenue (≥ {format_pct(threshold, 1)} threshold)"
        action = (
            f"Prioritize targeted win-back outreach review for the {format_int(ar_cnt)} At Risk repeat "
            "customers whose purchase recency is slipping."
        )
        reason = "At Risk revenue share meets or exceeds the configured warning threshold."
    else:
        headline = f"At Risk segment represents {format_pct(ar_rev_pct, 2)} of revenue (< {format_pct(threshold, 1)} threshold)"
        action = (
            f"Continue monitoring At Risk revenue share on Page 2; optionally evaluate low-cost win-back "
            f"tests for the {format_int(ar_cnt)} At Risk repeat buyers."
        )
        reason = f"At Risk alone is below the {format_pct(threshold, 1)} warning threshold."

    return InsightItem(
        rule_id="R09_AT_RISK_REVENUE",
        title="At Risk Segment Revenue Share",
        category="Customers & Retention",
        status=status,
        is_positive=False,
        headline=headline,
        observed_fact=(
            f"At Risk segment alone accounts for {format_pct(ar_rev_pct, 2)} of identified historical revenue "
            f"({format_int(ar_cnt)} customers / {format_pct(ar_cust_pct, 2)}).{combined_note}"
        ),
        recommended_action=action,
        reason=reason,
        owner="CRM",
        kpi_to_track="At Risk segment revenue share (%) and reactivation count",
        formula=formula,
        observed_value=ar_rev_pct,
        threshold_value=threshold,
        threshold_key="at_risk_revenue_warning_pct",
        unit="%",
        caveats=caveats,
    )


def _eval_r10_top_product_concentration(
    products_df: pd.DataFrame,
    threshold: float,
    include_non_product: bool,
) -> InsightItem:
    formula = "100 × sum(top 10 SKUs' revenue) / total eligible revenue"
    base_caveat = (
        "This metric measures only Top 10 SKU revenue concentration and does not establish "
        "overall catalog or business diversification.",
    )
    caveats = _with_np_caveat(base_caveat, include_non_product)

    if products_df.empty or float(products_df["revenue"].sum()) <= 0:
        return _skipped_item(
            "R10_TOP_PRODUCT_CONCENTRATION",
            "Top 10 SKU Revenue Share",
            "Products & Operations",
            formula,
            "No eligible product revenue in active scope.",
            "Merchandising",
            "Top 10 SKU revenue share (%)",
            threshold_value=threshold,
            threshold_key="top_product_pareto_pct",
            caveats=caveats,
        )

    ranked = products_df.sort_values(["revenue", "stock_code"], ascending=[False, True])
    total_rev = float(ranked["revenue"].sum())
    top_k = min(10, len(ranked))
    top10_rev = float(ranked.head(top_k)["revenue"].sum())
    share_pct = 100.0 * top10_rev / total_rev

    status: InsightStatus = "Warning" if share_pct >= threshold else "Healthy"
    if status == "Warning":
        headline = f"Top {top_k} SKUs account for {format_pct(share_pct, 2)} of revenue (≥ {format_pct(threshold, 1)} threshold)"
        action = (
            f"Monitor stock continuity and supplier exposure for the top {top_k} SKUs, and inspect "
            "whether concentration reflects intentional flagship demand or narrow assortment availability."
        )
        reason = f"Top {top_k} SKU concentration meets or exceeds the {format_pct(threshold, 1)} threshold."
    else:
        headline = f"Top {top_k} SKUs account for {format_pct(share_pct, 2)} of revenue (< {format_pct(threshold, 1)} threshold)"
        action = (
            f"Continue tracking Top {top_k} SKU revenue share alongside full-catalog Pareto distribution "
            "(R11) and SKU cancellation concentration (R14)."
        )
        reason = (
            f"Top {top_k} SKU share is below the {format_pct(threshold, 1)} threshold; "
            "this metric alone does not confirm overall catalog or business diversification."
        )

    return InsightItem(
        rule_id="R10_TOP_PRODUCT_CONCENTRATION",
        title="Top 10 SKU Revenue Share",
        category="Products & Operations",
        status=status,
        is_positive=False,
        headline=headline,
        observed_fact=(
            f"Top {top_k} SKUs generate {format_pct(share_pct, 2)} ({format_currency(top10_rev, compact=True)} "
            f"of {format_currency(total_rev, compact=True)} eligible revenue) across {format_int(len(ranked))} active SKUs."
        ),
        recommended_action=action,
        reason=reason,
        owner="Merchandising",
        kpi_to_track="Top 10 SKU revenue share (%)",
        formula=formula,
        observed_value=share_pct,
        threshold_value=threshold,
        threshold_key="top_product_pareto_pct",
        unit="%",
        caveats=caveats,
    )


def _eval_r11_long_tail_catalog(
    products_df: pd.DataFrame,
    include_non_product: bool,
) -> InsightItem:
    formula = "100 × count(Pareto Class C SKUs) / total_active_SKUs"
    base_caveat = (
        "Inventory levels, unit costs, margins, and holding/operational costs are unavailable "
        "in the UCI Online Retail dataset; revenue velocity alone should not drive SKU removal.",
    )
    caveats = _with_np_caveat(base_caveat, include_non_product)

    total_skus = int(len(products_df))
    if total_skus < MIN_SKUS_LONG_TAIL:
        return _skipped_item(
            "R11_LONG_TAIL_CATALOG",
            "Class C Long-Tail SKU Share",
            "Products & Operations",
            formula,
            f"Sample-size guard: requires ≥ {MIN_SKUS_LONG_TAIL} active SKUs (found {total_skus}).",
            "Merchandising",
            "Class C SKU count and low-velocity sell-through (with external margin/stock data)",
            threshold_value=FIXED_CLASS_C_SKU_SHARE_PCT,
            unit="%",
            caveats=caveats,
        )

    abc_counts = products_df["abc_class"].value_counts().to_dict()
    class_a = int(abc_counts.get("A", 0))
    class_c = int(abc_counts.get("C", 0))
    single_order_skus = int((products_df["orders"] == 1).sum())
    class_c_pct = 100.0 * class_c / total_skus
    class_a_pct = 100.0 * class_a / total_skus

    status: InsightStatus = "Info" if class_c_pct >= FIXED_CLASS_C_SKU_SHARE_PCT else "Healthy"
    if status == "Info":
        headline = f"Class C SKUs represent {format_pct(class_c_pct, 2)} of active catalog (≥ {format_pct(FIXED_CLASS_C_SKU_SHARE_PCT, 1)} fixed trigger)"
        action = (
            "Review low-velocity Class C and single-order SKUs alongside external cost, margin, "
            "and inventory records before making any assortment or merchandising changes."
        )
        reason = "Over half of active SKUs fall in the final 5% of observed revenue; further commercial review requires unavailable cost/stock data."
    else:
        headline = f"Class C SKUs represent {format_pct(class_c_pct, 2)} of active catalog (< {format_pct(FIXED_CLASS_C_SKU_SHARE_PCT, 1)} fixed trigger)"
        action = "Continue monitoring Pareto ABC class counts over time alongside external margin and inventory data."
        reason = f"Class C share is below the {format_pct(FIXED_CLASS_C_SKU_SHARE_PCT, 1)} fixed trigger."

    return InsightItem(
        rule_id="R11_LONG_TAIL_CATALOG",
        title="Class C Long-Tail SKU Share",
        category="Products & Operations",
        status=status,
        is_positive=False,
        headline=headline,
        observed_fact=(
            f"{format_int(class_c)} of {format_int(total_skus)} active SKUs ({format_pct(class_c_pct, 2)}) "
            f"are in Pareto Class C (last 5% of observed revenue); {format_int(single_order_skus)} SKUs "
            f"appear in only 1 order. Class A holds {format_int(class_a)} SKUs ({format_pct(class_a_pct, 2)})."
        ),
        recommended_action=action,
        reason=reason,
        owner="Merchandising",
        kpi_to_track="Class C SKU share (%) and external sell-through/margin metrics",
        formula=formula,
        observed_value=class_c_pct,
        threshold_value=FIXED_CLASS_C_SKU_SHARE_PCT,
        threshold_key=None,
        unit="%",
        caveats=caveats,
    )


def _eval_r12_peak_operating_slot(
    demand_heatmap: pd.DataFrame,
) -> InsightItem:
    formula = "argmax(distinct_invoices by weekday × hour_of_day)"
    caveats = (
        "Each weekday/hour cell counts distinct invoices touching that slot; an invoice spanning "
        "multiple slots is counted once per slot it touches.",
    )
    if demand_heatmap.empty:
        return _skipped_item(
            "R12_PEAK_OPERATING_SLOT",
            "Peak Order Window & Zero-Order Days",
            "Products & Operations",
            formula,
            "No order timestamps present in active scope.",
            "Operations",
            "Orders by weekday/hour slot",
            unit="count",
            caveats=caveats,
        )

    numeric_hm = demand_heatmap.apply(pd.to_numeric, errors="coerce")
    flat_vals = numeric_hm.to_numpy().ravel()
    if not all(_is_valid_number(v) for v in flat_vals):
        return _skipped_item(
            "R12_PEAK_OPERATING_SLOT",
            "Peak Order Window & Zero-Order Days",
            "Products & Operations",
            formula,
            "Demand heatmap contains missing or non-finite values.",
            "Operations",
            "Orders by weekday/hour slot",
            unit="count",
            caveats=caveats,
        )
    if any(float(v) < 0 for v in flat_vals):
        return _skipped_item(
            "R12_PEAK_OPERATING_SLOT",
            "Peak Order Window & Zero-Order Days",
            "Products & Operations",
            formula,
            "Demand heatmap contains negative invoice counts.",
            "Operations",
            "Orders by weekday/hour slot",
            unit="count",
            caveats=caveats,
        )
    if float(numeric_hm.to_numpy().sum()) == 0.0:
        return _skipped_item(
            "R12_PEAK_OPERATING_SLOT",
            "Peak Order Window & Zero-Order Days",
            "Products & Operations",
            formula,
            "No order timestamps present in active scope.",
            "Operations",
            "Orders by weekday/hour slot",
            unit="count",
            caveats=caveats,
        )

    stacked = numeric_hm.stack()
    top_slots = stacked.sort_values(ascending=False).head(3)
    slot_labels = []
    peak_count = 0.0
    for idx_i, ((dow, hr), val) in enumerate(top_slots.items()):
        cnt = int(val)
        if idx_i == 0:
            peak_count = float(cnt)
        day_lbl = _DAY_NAMES[int(dow)] if 0 <= int(dow) < 7 else f"Day {dow}"
        slot_labels.append(f"{day_lbl} {int(hr):02d}:00 ({format_int(cnt)} invoices)")

    day_totals = numeric_hm.sum(axis=1)
    zero_days = [_DAY_NAMES[int(d)] for d, total in day_totals.items() if int(total) == 0 and 0 <= int(d) < 7]
    zero_note = (
        f" Days with 0 recorded orders in scope: {', '.join(zero_days)}."
        if zero_days
        else " All 7 weekdays have at least 1 recorded order."
    )

    return InsightItem(
        rule_id="R12_PEAK_OPERATING_SLOT",
        title="Peak Order Window & Zero-Order Days",
        category="Products & Operations",
        status="Info",
        is_positive=False,
        headline=f"Peak order slot is {slot_labels[0]}",
        observed_fact=f"Top weekday/hour slots by distinct invoices: {', '.join(slot_labels)}.{zero_note}",
        recommended_action=(
            "Verify whether peak midday slots and any zero-order days reflect actual customer demand, "
            "operating hours, or invoice batch-posting schedules before changing staffing or campaign timing."
        ),
        reason="Recorded invoice timestamps may reflect internal processing schedules rather than exact customer checkout times.",
        owner="Operations",
        kpi_to_track="Distinct invoices by weekday/hour slot",
        formula=formula,
        observed_value=peak_count,
        threshold_value=None,
        threshold_key=None,
        unit="count",
        caveats=caveats,
    )


def _eval_r13_cancellation_value_share(
    kpis: ExecutiveKPIs,
    exclusion_audit: Mapping[str, Any],
    threshold: float,
    include_non_product: bool,
) -> InsightItem:
    formula = "100 × cancelled_value / (total_revenue + cancelled_value) ['C'-prefix invoices only]"
    caveats = _with_np_caveat((_CANCEL_CAVEAT,), include_non_product)
    cancel_share = kpis.cancelled_value_share_pct
    if cancel_share is None or not _is_valid_number(cancel_share):
        return _skipped_item(
            "R13_CANCELLATION_VALUE_SHARE",
            "Cancelled Invoice Value Share ('C' Prefix)",
            "Data Quality & Risk",
            formula,
            "Scoped cancellation audit data is unavailable.",
            "Operations / Finance",
            "Cancelled invoice value share (%) ['C' prefix]",
            threshold_value=threshold,
            threshold_key="cancellation_rate_warning_pct",
            caveats=caveats,
        )

    share_val = float(cancel_share)
    c_inv = int(kpis.cancelled_invoice_count or 0)
    c_val = float(exclusion_audit.get("cancelled_value") or 0.0)
    neg_rows = int(exclusion_audit.get("negative_adj_row_count") or 0)
    neg_units = int(exclusion_audit.get("negative_adj_units") or 0)
    neg_val = float(exclusion_audit.get("negative_adj_value") or 0.0)

    status: InsightStatus = "Warning" if share_val >= threshold else "Healthy"
    if status == "Warning":
        headline = f"'C'-prefix cancelled value share is {format_pct(share_val, 2)} (≥ {format_pct(threshold, 1)} threshold)"
        action = (
            "Audit the largest 'C'-prefixed credit memos alongside R14 SKU concentration to distinguish "
            "bulk entry corrections from recurring order cancellations."
        )
        reason = "Cancelled invoice value share meets or exceeds the configured value-share threshold."
    else:
        gap = threshold - share_val
        headline = f"'C'-prefix cancelled value share is {format_pct(share_val, 2)} (< {format_pct(threshold, 1)} threshold)"
        action = (
            f"Continue monitoring 'C'-prefixed value share ({gap:.2f} pp below threshold) "
            "and pair with SKU-level outlier monitoring (R14)."
        )
        reason = f"Observed value share is below the {format_pct(threshold, 1)} threshold."

    return InsightItem(
        rule_id="R13_CANCELLATION_VALUE_SHARE",
        title="Cancelled Invoice Value Share ('C' Prefix)",
        category="Data Quality & Risk",
        status=status,
        is_positive=False,
        headline=headline,
        observed_fact=(
            f"'C'-prefixed cancelled invoices total {format_int(c_inv)} invoices / {format_currency(c_val)} "
            f"({format_pct(share_val, 2)} of completed + cancelled value). "
            f"Non-'C' negative-quantity adjustments are tracked separately: {format_int(neg_rows)} rows, "
            f"{format_int(neg_units)} abs. units, {format_currency(neg_val)} value."
        ),
        recommended_action=action,
        reason=reason,
        owner="Operations / Finance",
        kpi_to_track="Cancelled invoice value share (%) and distinct 'C' invoice count",
        formula=formula,
        observed_value=share_val,
        threshold_value=threshold,
        threshold_key="cancellation_rate_warning_pct",
        unit="%",
        caveats=caveats,
    )


def _eval_r14_cancellation_outlier_conc(
    exclusion_audit: Mapping[str, Any],
    top_cancelled_skus: pd.DataFrame,
    include_non_product: bool,
) -> InsightItem:
    formula = "100 × sum(top 2 cancelled SKUs' value) / total 'C'-prefix cancelled_value"
    top10_freq_caveat = (
        "The frequency comparison examines only the supplied top-10 cancelled SKUs ranked by value; "
        "a higher-frequency SKU with lower total cancelled value may exist outside this list."
    )
    caveats = _with_np_caveat((_CANCEL_CAVEAT, top10_freq_caveat), include_non_product)

    raw_c_inv = exclusion_audit.get("cancelled_invoice_count")
    raw_cancel_val = exclusion_audit.get("cancelled_value")
    if not (_is_valid_number(raw_c_inv) and _is_valid_number(raw_cancel_val)):
        return _skipped_item(
            "R14_CANCELLATION_OUTLIER_CONC",
            "Cancelled Value Outlier Concentration",
            "Data Quality & Risk",
            formula,
            "Cancelled audit totals are missing or non-finite.",
            "Operations / Finance",
            "Cancelled value and invoice count per SKU",
            threshold_value=FIXED_CANCEL_TOP2_SHARE_PCT,
            unit="%",
            caveats=caveats,
        )

    c_inv = int(raw_c_inv)
    total_cancel_val = float(raw_cancel_val)
    if c_inv < MIN_CANCELLED_INVOICES_OUTLIER or total_cancel_val <= 0 or top_cancelled_skus.empty:
        return _skipped_item(
            "R14_CANCELLATION_OUTLIER_CONC",
            "Cancelled Value Outlier Concentration",
            "Data Quality & Risk",
            formula,
            f"Sample-size guard: requires ≥ {MIN_CANCELLED_INVOICES_OUTLIER} 'C'-prefix cancelled invoices with positive value (found {c_inv}).",
            "Operations / Finance",
            "Cancelled value and invoice count per SKU",
            threshold_value=FIXED_CANCEL_TOP2_SHARE_PCT,
            unit="%",
            caveats=caveats,
        )

    if not (
        all(_is_valid_number(v) for v in top_cancelled_skus["cancelled_value"])
        and all(_is_valid_number(v) for v in top_cancelled_skus["cancelled_invoices"])
    ):
        return _skipped_item(
            "R14_CANCELLATION_OUTLIER_CONC",
            "Cancelled Value Outlier Concentration",
            "Data Quality & Risk",
            formula,
            "Cancelled SKU table contains missing or non-finite values.",
            "Operations / Finance",
            "Cancelled value and invoice count per SKU",
            threshold_value=FIXED_CANCEL_TOP2_SHARE_PCT,
            unit="%",
            caveats=caveats,
        )

    by_val = top_cancelled_skus.sort_values(["cancelled_value", "stock_code"], ascending=[False, True]).reset_index(drop=True)
    top_k = min(2, len(by_val))
    top2 = by_val.head(top_k)
    top2_val = float(top2["cancelled_value"].sum())
    if top2_val < 0:
        return _skipped_item(
            "R14_CANCELLATION_OUTLIER_CONC",
            "Cancelled Value Outlier Concentration",
            "Data Quality & Risk",
            formula,
            "Top cancelled SKU value is negative.",
            "Operations / Finance",
            "Cancelled value and invoice count per SKU",
            threshold_value=FIXED_CANCEL_TOP2_SHARE_PCT,
            unit="%",
            caveats=caveats,
        )

    share_pct = 100.0 * top2_val / total_cancel_val
    if not _is_valid_number(share_pct) or share_pct > 100.0 + 1e-6:
        return _skipped_item(
            "R14_CANCELLATION_OUTLIER_CONC",
            "Cancelled Value Outlier Concentration",
            "Data Quality & Risk",
            formula,
            "Top cancelled SKU values exceed total cancelled value in audit summary.",
            "Operations / Finance",
            "Cancelled value and invoice count per SKU",
            threshold_value=FIXED_CANCEL_TOP2_SHARE_PCT,
            unit="%",
            caveats=caveats,
        )

    top2_desc = ", ".join(
        f"{r.stock_code} ({format_int(int(r.cancelled_invoices))} inv., {format_currency(float(r.cancelled_value))})"
        for r in top2.itertuples(index=False)
    )
    top2_codes = set(top2["stock_code"].astype(str).tolist())
    freq_note = ""
    by_freq = top_cancelled_skus.sort_values(["cancelled_invoices", "stock_code"], ascending=[False, True])
    if not by_freq.empty:
        freq_top = by_freq.iloc[0]
        if str(freq_top["stock_code"]) not in top2_codes:
            freq_note = (
                f" Highest-frequency SKU among the top 10 cancelled SKUs by value (not a full-catalog "
                f"frequency scan): {freq_top['stock_code']} ({format_int(int(freq_top['cancelled_invoices']))} "
                f"invoices, {format_currency(float(freq_top['cancelled_value']))})."
            )

    status: InsightStatus = "Warning" if share_pct >= FIXED_CANCEL_TOP2_SHARE_PCT else "Healthy"
    if status == "Warning":
        headline = f"Top {top_k} cancelled SKUs hold {format_pct(share_pct, 2)} of cancelled value (≥ {format_pct(FIXED_CANCEL_TOP2_SHARE_PCT, 1)} fixed trigger)"
        action = (
            "Separately inspect high-value low-count credit memos and high-frequency cancelled SKUs "
            "against source order/fulfillment records to determine root cause."
        )
        reason = "A small number of SKUs dominate total cancelled value, so aggregate rates alone can mask distinct outlier vs. recurring patterns."
    else:
        headline = f"Top {top_k} cancelled SKUs hold {format_pct(share_pct, 2)} of cancelled value (< {format_pct(FIXED_CANCEL_TOP2_SHARE_PCT, 1)} fixed trigger)"
        action = "Continue tracking both value-ranked and frequency-ranked cancelled SKUs."
        reason = f"Top-{top_k} SKU share of cancelled value is below the {format_pct(FIXED_CANCEL_TOP2_SHARE_PCT, 1)} fixed trigger."

    return InsightItem(
        rule_id="R14_CANCELLATION_OUTLIER_CONC",
        title="Cancelled Value Outlier Concentration",
        category="Data Quality & Risk",
        status=status,
        is_positive=False,
        headline=headline,
        observed_fact=(
            f"Top {top_k} cancelled SKUs — {top2_desc} — account for {format_pct(share_pct, 2)} "
            f"({format_currency(top2_val)} of {format_currency(total_cancel_val)} total 'C'-prefix value).{freq_note}"
        ),
        recommended_action=action,
        reason=reason,
        owner="Operations / Finance",
        kpi_to_track="Cancelled value (£) and invoice count per SKU",
        formula=formula,
        observed_value=share_pct,
        threshold_value=FIXED_CANCEL_TOP2_SHARE_PCT,
        threshold_key=None,
        unit="%",
        caveats=caveats,
    )


def _eval_r15_guest_data_gap(
    kpis: ExecutiveKPIs,
    threshold: float,
    include_non_product: bool,
) -> InsightItem:
    formula = "100 × guest_revenue / total_revenue"
    caveats = _with_np_caveat(
        ("Valid guest transactions are included in store/product metrics and excluded from RFM & cohort analytics.",),
        include_non_product,
    )
    if kpis.total_revenue <= 0 or not _is_valid_number(kpis.guest_revenue_pct):
        return _skipped_item(
            "R15_GUEST_DATA_GAP",
            "Guest Checkout Data Gap",
            "Data Quality & Risk",
            formula,
            "No valid positive revenue in active scope.",
            "Product / Data Engineering",
            "Share of orders/revenue linked to CustomerID (%)",
            threshold_value=threshold,
            threshold_key="guest_revenue_info_pct",
            caveats=caveats,
        )

    guest_pct = float(kpis.guest_revenue_pct)
    status: InsightStatus = "Info" if guest_pct >= threshold else "Healthy"
    if status == "Info":
        headline = f"Guest transactions represent {format_pct(guest_pct, 2)} of revenue (≥ {format_pct(threshold, 1)} threshold)"
        action = (
            "Evaluate low-friction identity-capture options (optional account linking or post-checkout "
            "ID mapping) to expand customer-level analytics coverage without adding checkout friction."
        )
        reason = "Revenue without CustomerID cannot be attributed to repeat-purchase, RFM, or cohort retention metrics."
    else:
        headline = f"Guest transactions represent {format_pct(guest_pct, 2)} of revenue (< {format_pct(threshold, 1)} threshold)"
        action = "Continue monitoring CustomerID coverage to keep RFM and cohort analyses representative."
        reason = f"Guest revenue share is below the {format_pct(threshold, 1)} info threshold."

    return InsightItem(
        rule_id="R15_GUEST_DATA_GAP",
        title="Guest Checkout Data Gap",
        category="Data Quality & Risk",
        status=status,
        is_positive=False,
        headline=headline,
        observed_fact=(
            f"Valid transactions missing CustomerID account for {format_pct(guest_pct, 2)} of revenue "
            f"({format_currency(kpis.guest_revenue)} across {format_int(kpis.guest_order_count)} orders)."
        ),
        recommended_action=action,
        reason=reason,
        owner="Product / Data Engineering",
        kpi_to_track="Share of orders and revenue with CustomerID (%)",
        formula=formula,
        observed_value=guest_pct,
        threshold_value=threshold,
        threshold_key="guest_revenue_info_pct",
        unit="%",
        caveats=caveats,
    )


def _eval_r16_partial_month_guard(
    kpis: ExecutiveKPIs,
    cohort_res: CohortAnalysisResult,
) -> InsightItem:
    formula = "count(partial calendar months in active scope)"
    partial_months = tuple(sorted(set(kpis.partial_months_present) | set(cohort_res.partial_months)))
    n_partial = len(partial_months)
    if n_partial > 0:
        months_str = ", ".join(partial_months)
        return InsightItem(
            rule_id="R16_PARTIAL_MONTH_GUARD",
            title="Incomplete Calendar Month Guard",
            category="Data Quality & Risk",
            status="Info",
            is_positive=False,
            headline=f"{n_partial} incomplete calendar month(s) detected: {months_str}",
            observed_fact=(
                f"Incomplete period(s) in active scope: {months_str}. These months are excluded from "
                "MoM growth comparisons, 3-month rolling averages, peak/trough complete-month rankings, "
                "and complete-month cohort KPIs."
            ),
            recommended_action=(
                f"Exclude {months_str} when reviewing period-over-period comparisons, and refresh with "
                "complete calendar-month data when newer extracts become available."
            ),
            reason="Partial calendar months understate monthly totals and distort growth or retention comparisons.",
            owner="Analytics",
            kpi_to_track="Calendar-month completeness in active dataset window",
            formula=formula,
            observed_value=float(n_partial),
            threshold_value=None,
            threshold_key=None,
            unit="count",
            caveats=(),
        )

    return InsightItem(
        rule_id="R16_PARTIAL_MONTH_GUARD",
        title="Incomplete Calendar Month Guard",
        category="Data Quality & Risk",
        status="Healthy",
        is_positive=False,
        headline="All observed months in active scope are complete calendar months",
        observed_fact="No partial calendar months were flagged by dataset boundaries or active date filters.",
        recommended_action="Continue verifying month boundaries whenever a new dataset extract is ingested.",
        reason="Complete calendar months ensure fair period-over-period comparisons.",
        owner="Analytics",
        kpi_to_track="Calendar-month completeness in active dataset window",
        formula=formula,
        observed_value=0.0,
        threshold_value=None,
        threshold_key=None,
        unit="count",
        caveats=(),
    )


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def evaluate_business_insights(
    *,
    kpis: ExecutiveKPIs,
    monthly_df: pd.DataFrame,
    peak_month: dict[str, Any] | None,
    trough_month: dict[str, Any] | None,
    country_df: pd.DataFrame,
    products_df: pd.DataFrame,
    demand_heatmap: pd.DataFrame,
    exclusion_audit: Mapping[str, Any],
    top_cancelled_skus: pd.DataFrame,
    rfm_res: RFMResult,
    cohort_res: CohortAnalysisResult,
    include_non_product: bool = False,
    thresholds: Mapping[str, float] | None = None,
) -> InsightReport:
    """Evaluate all 16 approved rule-based insights (R01–R16) deterministically.

    No database I/O or Streamlit calls happen here; callers pass already-computed M4/M6 outputs.
    """
    th = normalize_thresholds(thresholds)

    evaluated: list[InsightItem] = [
        _eval_r01_geo_concentration(country_df, th["country_concentration_pct"], include_non_product),
        _eval_r02_intl_aov_gap(country_df, include_non_product),
        _eval_r03_aov_skew(kpis, include_non_product),
        _eval_r04_monthly_revenue_spread(monthly_df, peak_month, trough_month, include_non_product),
        _eval_r05_customer_concentration(rfm_res, th["top_customer_pareto_pct"], include_non_product),
        _eval_r06_repeat_engine(rfm_res, include_non_product),
        _eval_r07_m1_retention(cohort_res, th["m1_retention_warning_pct"], include_non_product),
        _eval_r08_second_purchase_timing(cohort_res, include_non_product),
        _eval_r09_at_risk_revenue(rfm_res, th["at_risk_revenue_warning_pct"], include_non_product),
        _eval_r10_top_product_concentration(products_df, th["top_product_pareto_pct"], include_non_product),
        _eval_r11_long_tail_catalog(products_df, include_non_product),
        _eval_r12_peak_operating_slot(demand_heatmap),
        _eval_r13_cancellation_value_share(
            kpis, exclusion_audit, th["cancellation_rate_warning_pct"], include_non_product
        ),
        _eval_r14_cancellation_outlier_conc(exclusion_audit, top_cancelled_skus, include_non_product),
        _eval_r15_guest_data_gap(kpis, th["guest_revenue_info_pct"], include_non_product),
        _eval_r16_partial_month_guard(kpis, cohort_res),
    ]

    # Deterministic priority order: Warning -> Info -> Healthy -> Skipped, then Rule ID
    ordered = tuple(sorted(evaluated, key=lambda item: (_STATUS_SORT_ORDER[item.status], item.rule_id)))

    counts: dict[str, int] = {status: 0 for status in VALID_INSIGHT_STATUSES}
    pos_info_count = 0
    for item in ordered:
        counts[item.status] += 1
        if item.status == "Info" and item.is_positive:
            pos_info_count += 1

    disclosures_list = [HISTORICAL_REVENUE_DISCLOSURE, EXCLUSION_CANCELLATION_DISCLOSURE]
    if include_non_product:
        disclosures_list.append(_NON_PRODUCT_CAVEAT)
    if cohort_res.is_window_truncated:
        disclosures_list.append(_WINDOW_TRUNCATED_CAVEAT)

    partial_union = tuple(sorted(set(kpis.partial_months_present) | set(cohort_res.partial_months)))

    return InsightReport(
        items=ordered,
        thresholds_used=th,
        fixed_constants=dict(FIXED_RULE_CONSTANTS),
        status_counts=counts,
        positive_info_count=pos_info_count,
        include_non_product=bool(include_non_product),
        non_product_rows_present=int(kpis.non_product_rows_present),
        partial_months_present=partial_union,
        is_window_truncated=bool(cohort_res.is_window_truncated),
        disclosures=tuple(disclosures_list),
    )
