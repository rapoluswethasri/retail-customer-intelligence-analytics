-- Retail Customer Intelligence & Business Performance Analytics Platform
-- SQLite Analytical Schema (WAL mode + Foreign Keys enabled in connection.py)

CREATE TABLE IF NOT EXISTS ingestion_batches (
    batch_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    source_filename     TEXT NOT NULL,
    file_sha256         TEXT NOT NULL UNIQUE,
    ingested_at         TEXT NOT NULL,
    raw_row_count       INTEGER NOT NULL CHECK (raw_row_count >= 0),
    valid_row_count     INTEGER NOT NULL CHECK (valid_row_count >= 0),
    excluded_row_count  INTEGER NOT NULL CHECK (excluded_row_count >= 0),
    guest_valid_count   INTEGER NOT NULL DEFAULT 0 CHECK (guest_valid_count >= 0),
    non_product_count   INTEGER NOT NULL DEFAULT 0 CHECK (non_product_count >= 0),
    min_invoice_date    TEXT,
    max_invoice_date    TEXT,
    partial_final_month TEXT,
    is_active           INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1))
);

CREATE TABLE IF NOT EXISTS customers (
    customer_id         TEXT PRIMARY KEY,
    primary_country     TEXT NOT NULL,
    first_purchase_date TEXT NOT NULL,
    last_purchase_date  TEXT NOT NULL,
    cohort_month        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS products (
    stock_code          TEXT PRIMARY KEY,
    description         TEXT NOT NULL,
    is_non_product      INTEGER NOT NULL DEFAULT 0 CHECK (is_non_product IN (0, 1)),
    first_seen_date     TEXT
);

CREATE TABLE IF NOT EXISTS transactions (
    transaction_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id            INTEGER NOT NULL,
    invoice_no          TEXT NOT NULL,
    stock_code          TEXT NOT NULL,
    customer_id         TEXT,
    country             TEXT NOT NULL,
    invoice_date        TEXT NOT NULL,
    invoice_month       TEXT NOT NULL,
    day_of_week         INTEGER NOT NULL CHECK (day_of_week BETWEEN 0 AND 6),
    hour_of_day         INTEGER NOT NULL CHECK (hour_of_day BETWEEN 0 AND 23),
    quantity            INTEGER NOT NULL CHECK (quantity > 0),
    unit_price          REAL NOT NULL CHECK (unit_price > 0),
    line_revenue        REAL NOT NULL CHECK (line_revenue > 0),
    is_guest            INTEGER NOT NULL DEFAULT 0 CHECK (is_guest IN (0, 1)),
    is_non_product      INTEGER NOT NULL DEFAULT 0 CHECK (is_non_product IN (0, 1)),
    is_partial_month    INTEGER NOT NULL DEFAULT 0 CHECK (is_partial_month IN (0, 1)),
    FOREIGN KEY (batch_id) REFERENCES ingestion_batches(batch_id) ON DELETE CASCADE,
    FOREIGN KEY (stock_code) REFERENCES products(stock_code),
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id),
    CHECK ((is_guest = 1 AND customer_id IS NULL) OR (is_guest = 0 AND customer_id IS NOT NULL))
);

CREATE TABLE IF NOT EXISTS excluded_transactions (
    excluded_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    batch_id            INTEGER NOT NULL,
    invoice_no          TEXT,
    stock_code          TEXT,
    description         TEXT,
    quantity            INTEGER NOT NULL DEFAULT 0,
    invoice_date        TEXT,
    unit_price          REAL NOT NULL DEFAULT 0.0,
    customer_id         TEXT,
    country             TEXT,
    abs_line_value      REAL NOT NULL DEFAULT 0.0,
    exclusion_reason    TEXT NOT NULL CHECK (
        exclusion_reason IN (
            'invalid_schema_value',
            'exact_duplicate',
            'cancelled_invoice',
            'negative_quantity_adjustment',
            'zero_quantity_anomaly',
            'invalid_unit_price'
        )
    ),
    FOREIGN KEY (batch_id) REFERENCES ingestion_batches(batch_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS customer_rfm (
    customer_id         TEXT PRIMARY KEY,
    snapshot_date       TEXT NOT NULL,
    recency_days        INTEGER NOT NULL CHECK (recency_days >= 0),
    frequency_orders    INTEGER NOT NULL CHECK (frequency_orders >= 1),
    monetary_value      REAL NOT NULL CHECK (monetary_value > 0),
    r_score             INTEGER NOT NULL CHECK (r_score BETWEEN 1 AND 5),
    f_score             INTEGER NOT NULL CHECK (f_score BETWEEN 1 AND 5),
    m_score             INTEGER NOT NULL CHECK (m_score BETWEEN 1 AND 5),
    rfm_code            TEXT NOT NULL,
    segment             TEXT NOT NULL CHECK (
        segment IN (
            'Champions',
            'Loyal Customers',
            'Potential Loyalists',
            'New Customers',
            'At Risk',
            'Lost Customers'
        )
    ),
    is_repeat_customer  INTEGER NOT NULL DEFAULT 0 CHECK (is_repeat_customer IN (0, 1)),
    FOREIGN KEY (customer_id) REFERENCES customers(customer_id) ON DELETE CASCADE
);

-- ---------------------------------------------------------------------------
-- Performance Indexes
-- ---------------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_tx_date      ON transactions(invoice_date);
CREATE INDEX IF NOT EXISTS idx_tx_month     ON transactions(invoice_month);
CREATE INDEX IF NOT EXISTS idx_tx_country   ON transactions(country);
CREATE INDEX IF NOT EXISTS idx_tx_stock     ON transactions(stock_code);
CREATE INDEX IF NOT EXISTS idx_tx_invoice   ON transactions(invoice_no);
CREATE INDEX IF NOT EXISTS idx_tx_customer  ON transactions(customer_id) WHERE customer_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_tx_batch     ON transactions(batch_id);
CREATE INDEX IF NOT EXISTS idx_tx_filter    ON transactions(is_non_product, is_guest, invoice_month, country);
CREATE INDEX IF NOT EXISTS idx_excl_reason  ON excluded_transactions(exclusion_reason);
CREATE INDEX IF NOT EXISTS idx_excl_stock   ON excluded_transactions(stock_code);
CREATE INDEX IF NOT EXISTS idx_excl_batch   ON excluded_transactions(batch_id);
CREATE INDEX IF NOT EXISTS idx_rfm_segment  ON customer_rfm(segment);

-- ---------------------------------------------------------------------------
-- Analytical Views (Read-Only, excluding non-product codes by default)
-- ---------------------------------------------------------------------------
DROP VIEW IF EXISTS v_monthly_revenue;
CREATE VIEW v_monthly_revenue AS
SELECT
    t.invoice_month,
    ROUND(SUM(t.line_revenue), 2)                                                  AS revenue,
    COUNT(DISTINCT t.invoice_no)                                                   AS orders,
    COUNT(DISTINCT t.customer_id)                                                  AS identified_customers,
    SUM(t.quantity)                                                                AS units_sold,
    ROUND(SUM(t.line_revenue) / NULLIF(COUNT(DISTINCT t.invoice_no), 0), 2)        AS avg_order_value,
    ROUND(100.0 * SUM(CASE WHEN t.is_guest = 1 THEN t.line_revenue ELSE 0 END)
          / NULLIF(SUM(t.line_revenue), 0), 2)                                     AS guest_revenue_pct,
    MAX(t.is_partial_month)                                                        AS is_partial_month
FROM transactions t
WHERE t.is_non_product = 0
GROUP BY t.invoice_month
ORDER BY t.invoice_month;

DROP VIEW IF EXISTS v_country_revenue;
CREATE VIEW v_country_revenue AS
SELECT
    t.country,
    ROUND(SUM(t.line_revenue), 2)                                                  AS revenue,
    COUNT(DISTINCT t.invoice_no)                                                   AS orders,
    COUNT(DISTINCT t.customer_id)                                                  AS identified_customers,
    SUM(t.quantity)                                                                AS units_sold,
    ROUND(SUM(t.line_revenue) / NULLIF(COUNT(DISTINCT t.invoice_no), 0), 2)        AS avg_order_value,
    ROUND(100.0 * SUM(t.line_revenue)
          / NULLIF(SUM(SUM(t.line_revenue)) OVER (), 0), 2)                        AS revenue_share_pct
FROM transactions t
WHERE t.is_non_product = 0
GROUP BY t.country
ORDER BY revenue DESC;

DROP VIEW IF EXISTS v_product_performance;
CREATE VIEW v_product_performance AS
SELECT
    p.stock_code,
    p.description,
    p.is_non_product,
    SUM(t.quantity)                                                                AS units_sold,
    ROUND(SUM(t.line_revenue), 2)                                                  AS revenue,
    COUNT(DISTINCT t.invoice_no)                                                   AS orders,
    COUNT(DISTINCT t.customer_id)                                                  AS identified_customers,
    ROUND(SUM(t.line_revenue) / NULLIF(SUM(t.quantity), 0), 2)                     AS avg_realized_price
FROM transactions t
JOIN products p ON t.stock_code = p.stock_code
GROUP BY p.stock_code, p.description, p.is_non_product
ORDER BY revenue DESC;

DROP VIEW IF EXISTS v_customer_summary;
CREATE VIEW v_customer_summary AS
SELECT
    c.customer_id,
    c.primary_country,
    c.cohort_month,
    c.first_purchase_date,
    c.last_purchase_date,
    COUNT(DISTINCT t.invoice_no)                                                   AS total_orders,
    SUM(t.quantity)                                                                AS total_units,
    ROUND(SUM(t.line_revenue), 2)                                                  AS historical_revenue,
    ROUND(SUM(t.line_revenue) / NULLIF(COUNT(DISTINCT t.invoice_no), 0), 2)        AS avg_order_value,
    CASE WHEN COUNT(DISTINCT t.invoice_no) >= 2 THEN 1 ELSE 0 END                  AS is_repeat_customer
FROM customers c
JOIN transactions t ON c.customer_id = t.customer_id
WHERE t.is_non_product = 0
GROUP BY c.customer_id, c.primary_country, c.cohort_month, c.first_purchase_date, c.last_purchase_date
ORDER BY historical_revenue DESC;
