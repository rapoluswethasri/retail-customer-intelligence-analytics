"""Central configuration for the Retail Customer Intelligence Platform."""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
DB_PATH = PROCESSED_DATA_DIR / "retail_analytics.db"
SQL_DIR = BASE_DIR / "sql"
SCHEMA_SQL_PATH = SQL_DIR / "schema.sql"
ANALYTICAL_QUERIES_PATH = SQL_DIR / "analytical_queries.sql"

# ---------------------------------------------------------------------------
# Dataset Specification — UCI Online Retail (ID: 352)
# ---------------------------------------------------------------------------
UCI_DATASET_ID = 352
UCI_DATASET_URL = "https://archive.ics.uci.edu/dataset/352/online+retail"
UCI_DOWNLOAD_ZIP_URL = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
EXPECTED_COLUMNS: tuple[str, ...] = (
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
)

CURRENCY_SYMBOL = "£"
CURRENCY_CODE = "GBP"

# Known non-product / service / adjustment codes in UCI Online Retail
NON_PRODUCT_STOCKCODES: frozenset[str] = frozenset(
    {
        "POST",
        "DOT",
        "M",
        "D",
        "BANK CHARGES",
        "CRUK",
        "C2",
        "S",
        "AMAZONFEE",
        "B",
        "PADS",
        "DCGSSBOY",
        "DCGSSGIRL",
        "GIFT_0001_10",
        "GIFT_0001_20",
        "GIFT_0001_30",
        "GIFT_0001_40",
        "GIFT_0001_50",
    }
)

# Audit exclusion reason display labels (mutually exclusive priority order)
EXCLUSION_REASON_LABELS: dict[str, str] = {
    "invalid_schema_value": "Missing / Unparseable, Non-Finite, or Fractional-Quantity Fields",
    "exact_duplicate": "Exact Duplicate Rows",
    "cancelled_invoice": "Cancelled Invoices ('C' Prefix / Credit Memos)",
    "negative_quantity_adjustment": "Non-'C' Negative Quantity Adjustments",
    "zero_quantity_anomaly": "Zero-Quantity Anomalies",
    "invalid_unit_price": "Invalid Unit Price (<= £0)",
}

EXCLUSION_CANCELLATION_DISCLOSURE: str = (
    "The UCI Online Retail dataset does not distinguish pre-shipment cancellations "
    "from physical product returns. InvoiceNo values starting with 'C' are tracked as "
    "Cancelled Invoices (credit memos), while non-'C' negative quantities are tracked "
    "separately as inventory/quantity adjustments — never as verified customer returns."
)

HISTORICAL_REVENUE_DISCLOSURE: str = (
    "All customer revenue figures reflect observed historical purchases strictly within "
    "the dataset window. They are not predictive Customer Lifetime Value (CLV/LTV) estimates."
)

# ---------------------------------------------------------------------------
# RFM Segments (ordered display sequence)
# ---------------------------------------------------------------------------
RFM_SEGMENT_ORDER: tuple[str, ...] = (
    "Champions",
    "Loyal Customers",
    "Potential Loyalists",
    "New Customers",
    "At Risk",
    "Lost Customers",
)

# Explicit, explainable Frequency score bins: (min_orders, max_orders_inclusive_or_None, f_score)
RFM_FREQUENCY_BINS: tuple[tuple[int, int | None, int], ...] = (
    (1, 1, 1),
    (2, 2, 2),
    (3, 4, 3),
    (5, 7, 4),
    (8, None, 5),
)

RFM_SCORING_METHODOLOGY: str = (
    "Snapshot date is max(invoice_date) + 1 day within the active filter scope. "
    "Recency (inverted) and Monetary scores (1–5) use order-independent average percentile "
    "ranks mapped to equal quintiles so tied values always receive identical scores. "
    "Frequency scores (1–5) use fixed order-count bins: 1→1, 2→2, 3–4→3, 5–7→4, 8+→5. "
    "Segments are evaluated top-to-bottom in strict priority order so every customer "
    "maps to exactly one mutually exclusive segment."
)

RFM_SEGMENT_DESCRIPTIONS: dict[str, str] = {
    "Champions": "Bought recently, buy often, and spend the most (R≥4, F≥4, M≥4).",
    "Loyal Customers": "Frequent buyers with solid recency (F≥4, R≥3, excluding Champions).",
    "Potential Loyalists": "Recent customers with emerging repeat habits (R≥4, F in 2–3).",
    "New Customers": "First-time buyers acquired recently (R≥4, F=1).",
    "At Risk": "Repeat customers whose purchase recency is slipping (R in 2–3, F≥2).",
    "Lost Customers": "Long-inactive or lapsed one-time buyers (all remaining: R=1, or R in 2–3 and F=1).",
}

RFM_SEGMENT_ACTIONS: dict[str, str] = {
    "Champions": "Reward with VIP perks, early product launches, and referral programs.",
    "Loyal Customers": "Upsell complementary lines, promote bundles, and keep satisfaction high.",
    "Potential Loyalists": "Nurture with loyalty incentives and personalized second-order offers.",
    "New Customers": "Send structured onboarding guidance and a timed follow-up offer.",
    "At Risk": "Trigger win-back campaigns with targeted value reminders before churn.",
    "Lost Customers": "Run low-cost reactivation tests or suppress from high-spend campaigns.",
}

# ---------------------------------------------------------------------------
# Modern White & Green SaaS Palette
# ---------------------------------------------------------------------------
COLORS: dict[str, str] = {
    "bg": "#FFFFFF",
    "surface": "#F4F8F5",
    "surface_alt": "#ECF3EE",
    "border": "#DCE7DF",
    "primary": "#15803D",        # Emerald 700
    "primary_dark": "#064E3B",   # Emerald 900
    "primary_mid": "#16A34A",    # Green 600
    "accent": "#22C55E",         # Green 500
    "accent_soft": "#86EFAC",    # Green 300
    "accent_pale": "#DCFCE7",    # Green 100
    "teal": "#0D9488",
    "slate": "#111827",
    "slate_mid": "#374151",
    "muted": "#6B7280",
    "amber": "#D97706",          # Partial month / At Risk
    "coral": "#DC2626",          # Lost / Cancellations
    "coral_soft": "#FCA5A5",
    "blue_muted": "#0284C7",
}

SEGMENT_COLORS: dict[str, str] = {
    "Champions": "#064E3B",
    "Loyal Customers": "#15803D",
    "Potential Loyalists": "#22C55E",
    "New Customers": "#0D9488",
    "At Risk": "#D97706",
    "Lost Customers": "#DC2626",
}

CHART_COLOR_SCALE_GREEN: list[list[float | str]] = [
    [0.0, "#F4F8F5"],
    [0.25, "#BBF7D0"],
    [0.5, "#4ADE80"],
    [0.75, "#15803D"],
    [1.0, "#064E3B"],
]

# ---------------------------------------------------------------------------
# Default Insight Rule Thresholds (user-adjustable in UI)
# ---------------------------------------------------------------------------
DEFAULT_INSIGHT_THRESHOLDS: dict[str, float] = {
    "country_concentration_pct": 70.0,
    "top_customer_pareto_pct": 60.0,
    "top_product_pareto_pct": 25.0,
    "cancellation_rate_warning_pct": 5.0,  # Applies to 'C'-prefixed cancelled invoices only
    "m1_retention_warning_pct": 25.0,
    "at_risk_revenue_warning_pct": 20.0,
    "guest_revenue_info_pct": 10.0,
}

# ---------------------------------------------------------------------------
# Operational Limits
# ---------------------------------------------------------------------------
MAX_EXCEL_EXPORT_ROWS = 50_000
DEFAULT_SQL_ROW_LIMIT = 1_000
MAX_SQL_ROW_LIMIT = 10_000
MAX_SQL_RESULT_BYTES = 8 * 1024 * 1024  # 8 MiB estimated result-set size cap (not strict OS peak RAM)
SQL_FETCH_BATCH_SIZE = 1                # Default row-by-row streaming via cursor.fetchone()
MAX_SQL_FETCH_BATCH_SIZE = 10           # Hard upper ceiling on fetchmany() batch size
SQL_TIMEOUT_SECONDS = 10.0
APP_TITLE = "Retail Intelligence Platform"
APP_SUBTITLE = "Customer Intelligence & Business Performance Analytics"
