# Retail Customer Intelligence & Business Performance Analytics Platform

A local, single-user data analytics web application built with **Python**, **Streamlit**, **SQLite**, **Pandas**, **NumPy**, **Plotly**, and **OpenPyXL** for analysing the **UCI Online Retail Dataset (ID: 352)**.

It helps retail business owners, business analysts, and data analysts examine revenue performance, customer value and retention, product concentration, data-quality exclusions, ad-hoc SQL queries, and transparent rule-based business diagnostics — **without** predictive AI, fabricated forecasts, or unverified ROI/CLV claims.

> **Important Scope Note:** This is a read-focused **analytics platform**, not an e-commerce storefront, and does not include user authentication in its current version.

---

## Table of Contents

- [Problem Statement & Objectives](#problem-statement--objectives)
- [Key Features & Six Application Pages](#key-features--six-application-pages)
- [Baseline Dataset Summary (Verified Real UCI Run)](#baseline-dataset-summary-verified-real-uci-run)
- [Architecture & Data Processing Pipeline](#architecture--data-processing-pipeline)
- [Database Schema (SQLite)](#database-schema-sqlite)
- [Project Folder Structure](#project-folder-structure)
- [Technology Stack & Tested Versions](#technology-stack--tested-versions)
- [Installation & Quick Start](#installation--quick-start)
- [Analytics Methodology](#analytics-methodology)
- [SQL Security Model (Six-Layer Defense-in-Depth)](#sql-security-model-six-layer-defense-in-depth)
- [Export Safety & Limits](#export-safety--limits)
- [Testing & Verification Baseline](#testing--verification-baseline)
- [Screenshots](#screenshots)
- [Limitations & Analytical Disclosures](#limitations--analytical-disclosures)
- [Dataset Attribution](#dataset-attribution)

---

## Problem Statement & Objectives

Raw retail transaction logs typically contain noise that distorts KPIs if loaded blindly: duplicate rows, credit memos / cancelled invoices, non-product service codes (such as postage or bank charges), negative quantity adjustments, guest checkouts missing customer identifiers, and incomplete trailing calendar months.

This platform addresses those challenges with a reproducible, auditable analytics workflow:

1. **Preserve raw data integrity** — Raw source files are never mutated; every excluded record is quarantined in an audit table with an explicit reason.
2. **Deliver accurate multi-level KPIs** — Keep valid guest transactions in store-level revenue, order, country, and product metrics while excluding them from customer-specific RFM and cohort analysis.
3. **Separate diagnostic facts from recommendations** — Provide transparent, rule-based insights (16 rules across 4 standardized statuses) backed by observable data, owners, and KPIs to monitor.
4. **Enable safe SQL exploration** — Offer an interactive SQLite workbench protected by six layers of defense-in-depth so analysts can run `SELECT`, non-recursive CTEs, and `VALUES` queries safely.
5. **Produce safe, shareable reports** — Export filtered CSV and styled multi-sheet Excel workbooks with formula-injection protection and explicit row limits.

---

## Key Features & Six Application Pages

Global sidebar filters persist across pages: **date range**, **market focus** (All Markets, UK Only, International Only, or custom countries), and a **non-product StockCode toggle** (excluded by default), plus a reset button. Pages 1–4 and 6 apply these filters dynamically; Page 5 queries the full active SQLite database directly.

| Group | Page | Route | Key Capabilities |
|---|---|---|---|
| **Core Dashboards** | **1. Executive Overview** | `/overview` | Primary KPI strip (Revenue, Orders, Identified Customers, Units Sold, Mean/Median/IQR Order Value), secondary strip (Cancelled Invoice Value Share %, Guest Revenue Share %, Non-`C` Negative Quantity Adjustments), monthly combo trend (Revenue / Orders / Units + 3-month rolling average), UK vs. International donut, peak/trough complete-month chips, MoM growth chart, top countries bar chart (with UK toggle), weekday × hour demand heatmap, full-batch exclusion audit expander, and CSV/Excel exports. |
| **Core Dashboards** | **2. Customer Intelligence** | `/customers` | Full-population KPIs (Identified Customers, Repeat Customer Rate, Repeat Revenue Share, Avg Historical Revenue, Champions Revenue Share), mutually exclusive 6-segment RFM bar chart (share % or revenue £), repeat vs. one-time buyer comparison, order frequency distribution, R/F/M Score Distribution histograms (1–5), segment summary table, local segment/search filters scoped strictly to the customer directory, RFM scatter plot, and filtered exports. |
| **Core Dashboards** | **3. Product Performance** | `/products` | Active SKUs Sold, quantity-weighted Avg Realized Unit Price, Top 10 Products Revenue Share (calculated over full eligible product revenue), Class A SKU count, Top Cancelled SKUs count, Top/Bottom N rankings (by revenue, units, or orders with display-only `min_orders` slider), Pareto ABC curve, price vs. quantity scatter, top `'C'`-prefixed cancelled SKUs chart, and searchable product catalog exports. |
| **Advanced Analytics** | **4. Cohort Retention** | `/cohorts` | Monthly acquisition cohorts based on first purchase month within scope; weighted Month-1 and Month-3 retention KPIs showing exact numerator/denominator and eligible cohort counts, Avg Complete Cohort Size, Median Days to 2nd Order (deduplicated distinct orders), Best Complete M1 Cohort, interactive cohort heatmap (Retention %, Active Customers, or Average Observed Revenue per Active Customer) with partial-month `*` markers, decay curves, repeat vs. one-time breakdown by cohort, time-to-second-purchase histogram, weighted denominator breakdown expander, and exports. |
| **Advanced Analytics** | **5. SQL Analytics & Data Explorer** | `/sql-workbench` | Read-only SQLite editor with `Run Query`, row-limit selector (up to 10,000 rows), formatted SQL preview, 11 curated starter queries across analytical categories (revenue trends, geography, Pareto ABC, cohorts, RFM, cancellations, data-quality audits), Schema Explorer listing the 6 approved tables and 4 views with row counts and column metadata, execution KPIs (status, rows, duration, resource-limit enforcement notice), session query history (capped at 25 entries with clear control), and CSV/Excel exports with SQL metadata in `Methodology & Notes`. |
| **Advanced Analytics** | **6. Business Insights & Recommendations** | `/insights` | Evaluates 16 pure-Python diagnostic rules (`R01`–`R16`) across 4 categories (*Market & Revenue*, *Customers & Retention*, *Products & Operations*, *Data Quality & Risk*) and 4 statuses (`Warning`, `Info`, `Healthy`, `Skipped`). Features 4 summary KPI cards, **7 user-adjustable threshold controls** (with reset-to-defaults), a read-only expander displaying the **11 fixed constants & minimum sample guards**, two synthesis charts (`fig_insight_status_summary` and `fig_threshold_comparison`), local category/status/keyword/positive-only filters, insight cards separating *Observed Fact* from *Recommended Action* (with owner, KPI, and expandable evidence/caveats), and CSV/Excel exports. |

---

## Baseline Dataset Summary (Verified Real UCI Run)

Metrics below were verified directly against the loaded active batch (`Online Retail.xlsx`) in `data/processed/retail_analytics.db`:

- **Date Coverage:** `2010-12-01 08:26:00` to `2011-12-09 12:50:00` (`2011-12` flagged as an incomplete final month)
- **Raw Rows:** `541,909` (8 columns, GBP `£`)
- **Valid Cleaned Rows:** `524,878` (`522,513` product-only; `2,365` non-product across 18 `NON_PRODUCT_STOCKCODES`)
- **Excluded Audit Rows:** `17,031` (`cancelled_invoice`: `9,251`, `exact_duplicate`: `5,268`, `negative_quantity_adjustment`: `1,336`, `invalid_unit_price`: `1,176`)
- **Reconciliation:** `524,878 + 17,031 = 541,909`
- **Valid Guest Rows (missing `CustomerID`):** `132,186` (`131,363` product-only)

| Scope | Revenue (£) | Distinct Orders | Identified Customers | Countries |
|---|---:|---:|---:|---:|
| **Product-Only (Default)** | £10,246,924.34 | 19,773 | 4,334 | 38 |
| **All Valid (Incl. Non-Product Codes)** | £10,642,110.80 | 19,960 | 4,338 | 38 |

Additional verified baseline figures:
- **Units Sold (Product-Only):** `5,561,290`
- **Guest Revenue (Product-Only):** `£1,509,696.70` (`14.73%` of product-only revenue)
- **Cancelled `'C'` Invoices (Product-Only Scope):** `3,422` distinct invoices (`£475,901.16` absolute value; `4.44%` share)
- **Cancelled `'C'` Invoices (Full Audit Table, Incl. Non-Product Codes):** `3,836` distinct invoices (`£893,979.73` absolute value)
- **Persisted RFM Snapshot (`customer_rfm`, snapshot `2011-12-10`):** `4,334` customers across 6 segments — `Champions` (780, £5,354,019.59), `Loyal Customers` (216, £598,959.52), `Potential Loyalists` (685, £864,002.79), `New Customers` (238, £75,646.84), `At Risk` (906, £1,018,658.22), `Lost Customers` (1,509, £825,940.68)
- **Insight Rule Baseline (`R01`–`R16`, Product-Only, Full Window, All Markets):** `Warning`: 4 (`R01`, `R05`, `R07`, `R14`) · `Info`: 9 (`R06` flagged positive) · `Healthy`: 3 (`R09`, `R10`, `R13`) · `Skipped`: 0

*(Note: All figures are computed live from the active SQLite database — none are hardcoded into the UI.)*

---

## Architecture & Data Processing Pipeline

```text
  UCI Online Retail ZIP (one-click download)
  or Manual CSV / XLSX Upload (<= 200 MB)
  or Local file in data/raw/
                   │
                   ▼
   src/data/loader.py     — Atomic writes, SHA-256 hashing, ZIP-bomb guard
                   │
                   ▼
   src/data/validator.py  — 8-column schema validation, type/whitespace normalization
                   │
                   ▼
   src/data/cleaner.py    — Mutually exclusive quarantine rules (6 reasons)
                   │        Flags guest rows, non-product StockCodes, partial months
                   ▼
   src/db/repository.py   — Atomic SQLite ingestion (WAL + Foreign Keys + CHECKs)
                   │        Duplicate-file detection & explicit replacement guard
                   ▼
   data/processed/retail_analytics.db
                   │
        ┌──────────┴─────────────────────────────┐
        ▼                                        ▼
  src/analytics/ (pure Python)           src/db/sql_runner.py
  • metrics.py  (KPIs, Pareto, trends)   • 6-layer read-only engine
  • rfm.py      (RFM scoring & segments) • 11 starter queries (sql/analytical_queries.sql)
  • cohort.py   (retention & 2nd order)  • Schema catalog (6 tables, 4 views)
  • insights.py (R01–R16 rule engine)
        │                                        │
        └──────────┬─────────────────────────────┘
                   ▼
  src/ui/ (state caching, Plotly charts, reusable UI components, white & green CSS)
  src/pages/ (6 Streamlit pages)  +  src/utils/exports.py (CSV & Excel exports)
```

---

## Database Schema (SQLite)

Defined in [`sql/schema.sql`](sql/schema.sql) with WAL mode, foreign-key enforcement, CHECK constraints, and 12 targeted indexes:

**Approved Tables (6):**
1. `ingestion_batches` — File SHA-256 (unique), source filename, row counts (`raw`, `valid`, `excluded`, `guest_valid`, `non_product`), date bounds, `partial_final_month`, `is_active` flag.
2. `customers` — Identified customers (`customer_id`, `primary_country`, `first_purchase_date`, `last_purchase_date`, `cohort_month`).
3. `products` — Unique `stock_code`, `description`, `is_non_product`, `first_seen_date`.
4. `transactions` — Cleaned valid sales lines (`quantity > 0`, `unit_price > 0`, `line_revenue > 0`), calendar attributes (`invoice_month`, `day_of_week`, `hour_of_day`), `is_guest`, `is_non_product`, `is_partial_month`, enforcing `((is_guest = 1 AND customer_id IS NULL) OR (is_guest = 0 AND customer_id IS NOT NULL))`.
5. `excluded_transactions` — Quarantined audit rows with `abs_line_value` and `exclusion_reason` restricted to 6 approved categories.
6. `customer_rfm` — Persisted RFM snapshot (`snapshot_date`, `recency_days`, `frequency_orders`, `monetary_value`, `r_score`, `f_score`, `m_score`, `rfm_code`, `segment`, `is_repeat_customer`).

**Approved Analytical Views (4):**
- `v_monthly_revenue` — Monthly revenue, orders, identified customers, units, AOV, guest share %, partial-month flag (excludes non-product codes).
- `v_country_revenue` — Country ranking with window-function revenue share % (excludes non-product codes).
- `v_product_performance` — SKU revenue, units, orders, customers, average realized price (includes `is_non_product` flag).
- `v_customer_summary` — Historical customer spend, orders, units, AOV, and repeat flag (excludes non-product codes).

---

## Project Folder Structure

```text
retail-intelligence-platform/
├── app.py                        # Streamlit entrypoint & multi-page navigation
├── config.py                     # Paths, constants, disclosures, palette, limits
├── requirements.txt              # Minimum dependency specifiers (>=)
├── .streamlit/
│   └── config.toml               # Light white-and-green theme & server config
├── sql/
│   ├── schema.sql                # SQLite schema (6 tables, 12 indexes, 4 views)
│   └── analytical_queries.sql    # 11 curated starter queries for Page 5
├── data/
│   ├── raw/                      # Downloaded/uploaded raw files (gitignored)
│   └── processed/                # Active SQLite database & WAL/SHM (gitignored)
├── docs/
│   └── screenshots/              # Tracked documentation screenshots
├── src/
│   ├── data/
│   │   ├── loader.py             # UCI download, upload persistence, SHA-256
│   │   ├── validator.py          # Schema & type checks, normalization
│   │   └── cleaner.py            # Quarantine logic & audit summary builder
│   ├── db/
│   │   ├── connection.py         # WAL, FK, read-only URI connection helpers
│   │   ├── repository.py         # Atomic ingestion, half-open date queries, RFM persistence
│   │   └── sql_runner.py         # Six-layer read-only SQL execution engine
│   ├── analytics/
│   │   ├── metrics.py            # Executive KPIs, trends, Pareto ABC, heatmap, exclusions
│   │   ├── rfm.py                # Tie-safe RFM scoring & 6-segment classification
│   │   ├── cohort.py             # Monthly retention, partial-month rules, 2nd-order timing
│   │   └── insights.py           # 16 rule-based diagnostics (pure Python, zero Streamlit)
│   ├── ui/
│   │   ├── styles.py             # White & green SaaS CSS styling
│   │   ├── components.py         # Sidebar filters, onboarding, KPI cards, export toolbar
│   │   ├── state.py              # Cached data/analytics loaders & safe onboarding flow
│   │   └── charts.py             # Interactive Plotly chart builders
│   ├── pages/
│   │   ├── executive_overview.py # Page 1
│   │   ├── customer_intelligence.py # Page 2
│   │   ├── product_performance.py   # Page 3
│   │   ├── cohort_retention.py      # Page 4
│   │   ├── sql_explorer.py          # Page 5
│   │   └── business_insights.py     # Page 6
│   └── utils/
│       ├── exports.py            # Formula-safe CSV & styled Excel workbook builders
│       ├── formatting.py         # GBP currency, integer, percentage & day formatters
│       └── logging_config.py     # Shared application logger
└── tests/                        # 200 pytest unit, security, SQL, chart & UI smoke tests
    ├── conftest.py
    ├── test_loader.py            # 16 tests
    ├── test_validator.py         # 5 tests
    ├── test_cleaner.py           # 5 tests
    ├── test_repository.py        # 8 tests
    ├── test_metrics.py           # 7 tests
    ├── test_rfm.py               # 5 tests
    ├── test_cohort.py            # 9 tests
    ├── test_insights.py          # 50 tests
    ├── test_sql_runner.py        # 59 tests
    ├── test_exports.py           # 23 tests
    ├── test_charts.py            # 5 tests
    └── test_ui_smoke.py          # 8 tests
```

---

## Technology Stack & Tested Versions

[`requirements.txt`](requirements.txt) intentionally specifies open lower bounds (`>=`). Exact versions tested and verified in this environment:

| Component | `requirements.txt` | Tested Version |
|---|---|---|
| Python | — | `3.12.16` |
| SQLite (stdlib) | — | `3.45.1` |
| Streamlit | `>=1.40.0` | `1.69.0` |
| Pandas | `>=2.2.0` | `3.1.2` |
| NumPy | `>=1.26.0` | `2.5.5` |
| Plotly | `>=5.24.0` | `7.2.0` |
| OpenPyXL | `>=3.1.5` | `3.1.5` |
| Pytest | `>=8.3.0` | `9.2.0` |

Theme settings in [`.streamlit/config.toml`](.streamlit/config.toml) configure a clean light white-and-green palette (`#15803D` primary, `#FFFFFF` background, `#F4F8F5` surface, `#111827` text), `maxUploadSize = 200` MB, `headless = true`, and `gatherUsageStats = false`.

---

## Installation & Quick Start

### 1. Clone and create a virtual environment

```bash
git clone <your-repo-url>
cd retail-intelligence-platform
python3 -m venv .venv
source .venv/bin/activate      # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Launch the application

```bash
streamlit run app.py
```

By default, Streamlit serves locally at `http://localhost:8501`.

### 3. Provision the dataset (First-Run Onboarding)

When no active SQLite database is detected (`data/processed/retail_analytics.db`), the app automatically displays the onboarding screen with three safe options:

1. **One-Click UCI Download** — Downloads the official UCI Online Retail ZIP (`online+retail.zip`, capped at `100 MB` download / `250 MB` extracted zip-bomb guard), writes atomically into `data/raw/`, validates, cleans, and ingests into SQLite.
2. **Manual CSV / XLSX Upload** — Offline fallback accepting `.csv` or `.xlsx` files matching the 8 required UCI columns (max `200 MB`).
3. **Detected Local File** — If `Online Retail.xlsx` (or another supported file) already exists in `data/raw/`, select and ingest it without re-downloading.

Safety guarantees during onboarding:
- Validation and cleaning complete before any database write.
- Replacing an already active dataset requires **explicit user confirmation** via checkbox.
- Baseline RFM persistence runs after ingestion using `overwrite=False`; if RFM persistence fails, ingestion and RFM statuses are reported separately.
- All cached data loaders are invalidated immediately after successful ingestion.

---

## Analytics Methodology

### Data Cleaning & Quarantine Order
Each raw row is evaluated against mutually exclusive priority rules in [`src/data/cleaner.py`](src/data/cleaner.py):
1. `invalid_schema_value` — Missing/unparseable required fields, non-finite numbers, or fractional quantities.
2. `exact_duplicate` — Duplicate transaction records.
3. `cancelled_invoice` — `InvoiceNo` beginning with `'C'` (tracked as credit memos, **not** verified physical returns).
4. `negative_quantity_adjustment` — Non-`'C'` rows with negative quantities.
5. `zero_quantity_anomaly` — Rows with `Quantity == 0`.
6. `invalid_unit_price` — Rows with `UnitPrice <= £0`.

Known non-product StockCodes (18 codes in `config.NON_PRODUCT_STOCKCODES`, including `POST`, `DOT`, `M`, `D`, `BANK CHARGES`, `CRUK`, `C2`, `S`, `AMAZONFEE`, `B`, `PADS`, `DCGSSBOY`, `DCGSSGIRL`, and `GIFT_0001_10`–`GIFT_0001_50`) are flagged with `is_non_product = 1` and excluded by default with a sidebar toggle to include them.

### Date Filtering & Partial Months
- Repository date filtering uses **half-open bounds** (`>= start_date` and `< end_date + 1 day`) so fractional-second timestamps on the selected end date are always included.
- A calendar month is considered **complete** only if both the selected date window AND the full active dataset boundaries (`dataset_min_date` / `dataset_max_date`) cover the entire calendar month.
- Incomplete months (such as `2011-12`, ending `2011-12-09`) are highlighted and excluded from MoM growth, rolling 3-month averages, peak/trough comparisons, and complete-month weighted cohort KPIs.

### RFM Segmentation
- **Snapshot date:** `max(invoice_date) + 1 day` within the active filter scope (`2011-12-10` on the full UCI batch).
- **Recency (inverted) & Monetary (1–5):** Order-independent average percentile ranks mapped to quintiles so tied values always receive identical scores.
- **Frequency (1–5):** Explicit fixed order-count bins (`1→1`, `2→2`, `3–4→3`, `5–7→4`, `8+→5`).
- **6 mutually exclusive segments** (strict top-to-bottom priority order):
  1. `Champions`: `R≥4, F≥4, M≥4`
  2. `Loyal Customers`: `F≥4, R≥3` (excluding Champions)
  3. `Potential Loyalists`: `R≥4, F in 2–3`
  4. `New Customers`: `R≥4, F=1`
  5. `At Risk`: `R in 2–3, F≥2`
  6. `Lost Customers`: all remaining (`R=1`, or `R in 2–3` and `F=1`)

### Pareto ABC & Product Share
- Pareto ABC classes (`A`, `B`, `C`) and **Top 10 Products Revenue Share** (`100 × top 10 SKU revenue / total eligible product revenue`) are computed over the **full eligible product population** for the active global filters. Local ABC filters, keyword searches, and the `min_orders` display slider never silently alter those denominators.

### Cohort Retention
- Weighted retention at month index *k*: `R(k) = 100 × sum(active customers in eligible cohorts at k) / sum(original sizes of those same eligible cohorts)`.
- Each index evaluates eligibility independently using only cohorts where both the acquisition month and target month are complete calendar months.
- Time to second purchase deduplicates invoice lines into distinct orders ordered by earliest `InvoiceDate`, excludes one-time buyers, and handles same-day repeat orders (`0` days).

### Business Insights Engine (`R01`–`R16`)
Pure-Python diagnostic engine in [`src/analytics/insights.py`](src/analytics/insights.py) with **zero Streamlit imports**:
- **4 standardized statuses:** `Warning`, `Info`, `Healthy`, `Skipped`. Positive factual highlights use `status="Info"` with `is_positive=True`.
- **7 user-adjustable thresholds** (`config.DEFAULT_INSIGHT_THRESHOLDS`):
  - `country_concentration_pct` (`70.0%`)
  - `top_customer_pareto_pct` (`60.0%`)
  - `top_product_pareto_pct` (`25.0%`)
  - `cancellation_rate_warning_pct` (`5.0%` — `'C'`-prefixed cancelled invoices only)
  - `m1_retention_warning_pct` (`25.0%`)
  - `at_risk_revenue_warning_pct` (`20.0%`)
  - `guest_revenue_info_pct` (`10.0%`)
- **11 fixed constants & sample guards** (read-only in UI): `FIXED_INTL_AOV_RATIO` (`1.5`), `FIXED_AOV_SKEW_RATIO` (`1.5`), `FIXED_MONTHLY_SPREAD_RATIO` (`2.0`), `FIXED_CLASS_C_SKU_SHARE_PCT` (`50.0`), `FIXED_CANCEL_TOP2_SHARE_PCT` (`40.0`), plus minimum sample guards for international orders (`20`), complete months (`3`), customers (`30`), repeat customers (`10`), SKUs (`20`), and cancelled invoices (`5`).

| Category | Rules |
|---|---|
| **Market & Revenue** | `R01_GEO_CONCENTRATION` · `R02_INTL_AOV_GAP` · `R03_AOV_WHOLESALE_SKEW` · `R04_MONTHLY_REVENUE_SPREAD` |
| **Customers & Retention** | `R05_CUSTOMER_CONCENTRATION` · `R06_REPEAT_ENGINE` · `R07_M1_RETENTION` · `R08_SECOND_PURCHASE_TIMING` · `R09_AT_RISK_REVENUE` |
| **Products & Operations** | `R10_TOP_PRODUCT_CONCENTRATION` · `R11_LONG_TAIL_CATALOG` · `R12_PEAK_OPERATING_SLOT` |
| **Data Quality & Risk** | `R13_CANCELLATION_VALUE_SHARE` · `R14_CANCELLATION_OUTLIER_CONC` · `R15_GUEST_DATA_GAP` · `R16_PARTIAL_MONTH_GUARD` |

---

## SQL Security Model (Six-Layer Defense-in-Depth)

Page 5 executes user SQL through [`src/db/sql_runner.py`](src/db/sql_runner.py) using six layered controls:

1. **Comment/String-Aware Lexical Validator** — Enforces `<= 20,000` UTF-8 bytes, single statement only, permits only `SELECT`, non-recursive `WITH`, and `VALUES`, blocks `WITH RECURSIVE` and mutating/admin keywords (while permitting `REPLACE(...)` strictly as a string function call, never `REPLACE INTO`).
2. **Read-Only SQLite URI Connection** — Connects with `?mode=ro` and `PRAGMA query_only = ON` (never uses `executescript`).
3. **Connection-Level Resource Limits** — Applies 8 `Connection.setlimit()` caps and verifies every one with `getlimit()` (reporting any unsupported/mismatched limit honestly rather than claiming enforcement):
   - `SQLITE_LIMIT_LENGTH`: `1,048,576` bytes (1 MiB max single value)
   - `SQLITE_LIMIT_SQL_LENGTH`: `20,000` UTF-8 bytes
   - `SQLITE_LIMIT_COLUMN`: `100` columns
   - `SQLITE_LIMIT_ATTACHED`: `0` attached databases
   - `SQLITE_LIMIT_EXPR_DEPTH`: `64`
   - `SQLITE_LIMIT_COMPOUND_SELECT`: `10`
   - `SQLITE_LIMIT_VDBE_OP`: `25,000`
   - `SQLITE_LIMIT_LIKE_PATTERN_LENGTH`: `200`
4. **Default-Deny SQLite Authorizer** — Allowlists only the **6 approved tables** and **4 approved views** plus **44 analytical SQLite functions** (`ALLOWED_FUNCTIONS`). Blocks `sqlite_master`/`sqlite_schema`/temp objects, writes, DDL, `PRAGMA`, `ATTACH`/`DETACH`, transactions, recursive CTEs (`SQLITE_RECURSIVE`), and unapproved functions (`load_extension`, `readfile`, `writefile`, `zeroblob`, `randomblob`, `printf`, etc.).
5. **Cooperative Timeout & Bounded Incremental Fetching** — Sets `set_progress_handler()` every `2,000` VM instructions (`10.0 s` timeout), enforces a hard row cap (default `1,000`, max `10,000`), streams row-by-row via `cursor.fetchone()` by default (hard-capped batch ceiling `<= 10` rows), and enforces an **`8 MiB` estimated result-set payload accounting cap** with immediate BLOB normalization and buffer clearing.
6. **Sanitization, Deduplication & Cleanup** — Deterministic unique column deduplication, path/traceback stripping on errors, explicit `MemoryError` handling during execution/fetch/DataFrame creation, and guaranteed removal of authorizers/progress handlers plus cursor/connection closure on every exit path.

**Curated Starter Queries (11 in [`sql/analytical_queries.sql`](sql/analytical_queries.sql)):**
`monthly_revenue_trend`, `country_revenue_share`, `product_pareto_abc`, `top_customer_per_country`, `repeat_vs_onetime`, `sql_cohort_retention`, `cancellations_and_returns` (product-only scope matching M4), `rfm_segment_summary`, `guest_vs_identified_revenue`, `hourly_order_patterns`, `exclusion_reason_audit`.

---

## Export Safety & Limits

Implemented in [`src/utils/exports.py`](src/utils/exports.py):

- **CSV Formula-Injection Protection** — Serializes UTF-8 with BOM (`utf-8-sig`) and prefixes string-only cells starting with `\t`, `\r`, `\n`, or leading whitespace/control characters followed by `=`, `+`, `-`, or `@` with a leading apostrophe (`'`). Numeric columns (including negative integers and floats) remain strictly numeric.
- **Excel Worksheet Row Guard** — Enforces **`50,000` DATA rows per worksheet** (excluding the 1 header row, max `50,001` physical Excel rows). Oversized exports raise a clear message and offer CSV instead — data is **never** silently truncated.
- **Workbook Styling & Auditability** — Styled green headers, frozen header rows, auto-filters, GBP/percentage/integer number formats, sheet-name sanitization (`<= 31` chars), and a `Methodology & Notes` worksheet documenting scope, disclosures, and (on Page 5/6) SQL metadata or thresholds/constants.

---

## Testing & Verification Baseline

Run the full test suite from the project root:

```bash
.venv/bin/pytest -v
```

**Verified baseline (commit `b4273e1`):** `200 passed in 131.06s (0:02:11)` — `0` failed, `0` skipped, `0` warnings.

| Test File | Count | Coverage Focus |
|---|---:|---|
| `tests/test_loader.py` | 16 | Upload/download validation, size caps, ZIP-bomb guard, atomic writes & cleanup |
| `tests/test_validator.py` | 5 | Missing/extra columns, anomalies, blank values, non-mutation |
| `tests/test_cleaner.py` | 5 | Quarantine precedence, duplicates, guest/non-product flags, non-mutation |
| `tests/test_repository.py` | 8 | Schema constraints, FKs, half-open date filters, replacement & rollback |
| `tests/test_metrics.py` | 7 | KPIs, MoM/rolling masks, Pareto ABC independence, heatmap slot counting, cancellations |
| `tests/test_rfm.py` | 5 | Tie-safe scoring, segment exclusivity, repeat/one-time reconciliation |
| `tests/test_cohort.py` | 9 | Partial-month completeness rules, weighted retention, 2nd-order timing, SQL parity |
| `tests/test_insights.py` | 50 | All 16 rules (`R01`–`R16`), boundaries, edge cases, disclosures, real UCI assertions |
| `tests/test_sql_runner.py` | 59 | Lexical validation, authorizer allowlist, 8 resource limits, `8 MiB` cap, timeout, cleanup, starter queries, cohort SQL hash |
| `tests/test_exports.py` | 23 | Formula-injection safety, numeric preservation, `50,000`-row guard, workbook metadata |
| `tests/test_charts.py` | 5 | Plotly figure generation, empty/non-finite safety, synthesis charts |
| `tests/test_ui_smoke.py` | 8 | Safe onboarding, AppTest coverage across Pages 1–3, 5, and 6, route registration |

---

## Screenshots

All six application pages captured at `1280×712` under the default global scope (`2010-12-01` to `2011-12-09`, All Markets, Product Sales Only):

### 1. Executive Overview (`/overview`)
![Executive Overview](docs/screenshots/final/01-executive-overview.png)

### 2. Customer Intelligence (`/customers`)
![Customer Intelligence](docs/screenshots/final/02-customer-intelligence.png)

### 3. Product Performance (`/products`)
![Product Performance](docs/screenshots/final/03-product-performance.png)

### 4. Cohort Retention (`/cohorts`)
![Cohort Retention](docs/screenshots/final/04-cohort-retention.png)

### 5. SQL Analytics & Data Explorer (`/sql-workbench`)
![SQL Analytics & Data Explorer](docs/screenshots/final/05-sql-workbench.png)

### 6. Business Insights & Recommendations (`/insights`)
![Business Insights & Recommendations](docs/screenshots/final/06-business-insights.png)

---

## Limitations & Analytical Disclosures

1. **Historical Data Only (Not Predictive CLV/LTV):** All revenue figures represent observed historical purchases strictly within the dataset window (`2010-12-01`–`2011-12-09`). They are **not** predictive Customer Lifetime Value estimates, forecasts, or ML outputs.
2. **Cancelled Invoices ≠ Verified Physical Returns:** The UCI dataset does not distinguish pre-shipment cancellations from physical returns. `'C'`-prefixed `InvoiceNo` rows are tracked as cancelled invoices (credit memos); non-`'C'` negative quantities are quarantined separately as inventory/quantity adjustments.
3. **Guest Checkout Visibility:** `132,186` valid rows (`131,363` product-only; `£1,509,696.70` product-only revenue) lack a `CustomerID`. They remain in store-level metrics (revenue, orders, countries, products) but are excluded from RFM segmentation and cohort retention.
4. **Incomplete Final Month & Single-Year Coverage:** December 2011 ends on `2011-12-09` and is excluded from complete-month comparisons. With roughly one year of history, monthly spread metrics (`R04`) do **not** claim recurring seasonality.
5. **Missing Cost & Inventory Data:** Product cost, margin, inventory holding costs, and marketing spend are unavailable in the UCI dataset; insights (e.g., `R11`) flag catalog concentration without claiming holding costs, ROI, or automatic SKU removal.
6. **Top-10 Cancellation Concentration Caveat (`R14`):** Ranks cancelled SKUs by absolute cancelled value (and checks top-10 frequency context); it does not establish full SKU-level cancellation or physical-return rates.
7. **Selected-Window vs. Lifetime First Purchase:** When global start-date filters narrow the dataset, cohort acquisition months reflect the *selected window's* first purchase rather than a customer's true lifetime first purchase.
8. **SQL Engine Resource-Limit Caveats:**
   - The `8 MiB` SQL result limit is an *estimated payload accounting cap*, not a strict OS peak-process-memory guarantee (Python object overhead, SQLite cache, sorts, and DataFrame allocation consume additional RAM).
   - SQLite's `set_progress_handler()` timeout is cooperative and cannot interrupt a single blocking C function call mid-execution until it returns to the VM.
9. **Single-User Local Design:** No authentication, multi-tenant isolation, or remote deployment hardening is included.
10. **Open Dependency Bounds:** `requirements.txt` uses `>=` lower bounds; pin versions if reproducing in a locked production environment.

---

## Dataset Attribution

- **Dataset:** Online Retail Dataset (UCI Machine Learning Repository, ID: `352`)
- **Source Page:** https://archive.ics.uci.edu/dataset/352/online+retail
- **Direct Archive:** https://archive.ics.uci.edu/static/public/352/online+retail.zip
- **Citation:** Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0). Reuse and adaptation are permitted subject to appropriate attribution.
- **Version Control Note:** Raw data files are excluded from version control via `.gitignore` and provisioned locally on first run.
