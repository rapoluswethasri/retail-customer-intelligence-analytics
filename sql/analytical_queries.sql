-- @id: monthly_revenue_trend
-- @title: Monthly Revenue, MoM Growth & 3-Month Rolling Average
-- @category: Revenue & Trends
-- @concepts: CTE, GROUP BY, Window Functions (LAG, AVG OVER)
-- @description: Tracks monthly revenue, order volume, complete-month MoM growth, and complete 3-month rolling average. Masks incomplete or non-consecutive windows as NULL.
WITH monthly AS (
    SELECT
        invoice_month,
        (CAST(SUBSTR(invoice_month, 1, 4) AS INTEGER) * 12)
            + CAST(SUBSTR(invoice_month, 6, 2) AS INTEGER) AS month_num,
        ROUND(SUM(line_revenue), 2) AS revenue,
        COUNT(DISTINCT invoice_no) AS orders,
        COUNT(DISTINCT customer_id) AS identified_customers,
        SUM(quantity) AS units_sold,
        MAX(is_partial_month) AS is_partial_month
    FROM transactions
    WHERE is_non_product = 0
    GROUP BY invoice_month
),
windowed AS (
    SELECT
        *,
        LAG(month_num, 1) OVER (ORDER BY month_num) AS prev_month_num,
        LAG(revenue, 1) OVER (ORDER BY month_num) AS prev_month_revenue,
        LAG(is_partial_month, 1) OVER (ORDER BY month_num) AS prev_is_partial,
        LAG(month_num, 2) OVER (ORDER BY month_num) AS prev2_month_num,
        LAG(is_partial_month, 2) OVER (ORDER BY month_num) AS prev2_is_partial,
        AVG(revenue) OVER (
            ORDER BY month_num
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS raw_rolling_3m_avg
    FROM monthly
)
SELECT
    invoice_month,
    revenue,
    orders,
    identified_customers,
    units_sold,
    ROUND(revenue / NULLIF(orders, 0), 2) AS avg_order_value,
    prev_month_revenue,
    CASE
        WHEN is_partial_month = 0
         AND prev_is_partial = 0
         AND (month_num - prev_month_num) = 1
         AND prev_month_revenue > 0
        THEN ROUND(100.0 * (revenue - prev_month_revenue) / prev_month_revenue, 2)
        ELSE NULL
    END AS mom_growth_pct,
    CASE
        WHEN is_partial_month = 0
         AND prev_is_partial = 0
         AND prev2_is_partial = 0
         AND prev2_month_num IS NOT NULL
         AND (month_num - prev2_month_num) = 2
        THEN ROUND(raw_rolling_3m_avg, 2)
        ELSE NULL
    END AS rolling_3m_avg_revenue,
    is_partial_month
FROM windowed
ORDER BY invoice_month;

-- @id: country_revenue_share
-- @title: Country Revenue Ranking & Cumulative Share
-- @category: Geography
-- @concepts: GROUP BY, Window Functions (RANK, SUM OVER)
-- @description: Ranks countries by net valid sales revenue and calculates revenue share percentage and cumulative share.
WITH country_totals AS (
    SELECT
        country,
        ROUND(SUM(line_revenue), 2) AS revenue,
        COUNT(DISTINCT invoice_no) AS orders,
        COUNT(DISTINCT customer_id) AS identified_customers,
        SUM(quantity) AS units_sold
    FROM transactions
    WHERE is_non_product = 0
    GROUP BY country
)
SELECT
    RANK() OVER (ORDER BY revenue DESC) AS revenue_rank,
    country,
    revenue,
    orders,
    identified_customers,
    units_sold,
    ROUND(revenue / NULLIF(orders, 0), 2) AS avg_order_value,
    ROUND(100.0 * revenue / NULLIF(SUM(revenue) OVER (), 0), 2) AS revenue_share_pct,
    ROUND(
        100.0 * SUM(revenue) OVER (ORDER BY revenue DESC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
        / NULLIF(SUM(revenue) OVER (), 0),
        2
    ) AS cumulative_share_pct
FROM country_totals
ORDER BY revenue DESC;

-- @id: product_pareto_abc
-- @title: Top Products & Pareto ABC Revenue Classification
-- @category: Products
-- @concepts: JOIN, CTE, Window Functions (SUM OVER)
-- @description: Joins transactions with the products dimension to compute cumulative revenue share and classify SKUs into Pareto A (80%), B (80-95%), and C (>95%).
WITH product_sales AS (
    SELECT
        p.stock_code,
        p.description,
        SUM(t.quantity) AS units_sold,
        ROUND(SUM(t.line_revenue), 2) AS revenue,
        COUNT(DISTINCT t.invoice_no) AS orders
    FROM transactions t
    JOIN products p ON t.stock_code = p.stock_code
    WHERE t.is_non_product = 0
    GROUP BY p.stock_code, p.description
),
ranked AS (
    SELECT
        *,
        ROUND(100.0 * revenue / NULLIF(SUM(revenue) OVER (), 0), 3) AS revenue_share_pct,
        ROUND(
            100.0 * SUM(revenue) OVER (ORDER BY revenue DESC, stock_code ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
            / NULLIF(SUM(revenue) OVER (), 0),
            2
        ) AS cumulative_revenue_pct
    FROM product_sales
)
SELECT
    stock_code,
    description,
    units_sold,
    orders,
    revenue,
    revenue_share_pct,
    cumulative_revenue_pct,
    CASE
        WHEN cumulative_revenue_pct <= 80.0 THEN 'A'
        WHEN cumulative_revenue_pct <= 95.0 THEN 'B'
        ELSE 'C'
    END AS abc_class
FROM ranked
ORDER BY revenue DESC
LIMIT 50;

-- @id: top_customer_per_country
-- @title: Top Customer by Historical Revenue per Country
-- @category: Customers
-- @concepts: CTE, JOIN, Window Functions (ROW_NUMBER PARTITION BY)
-- @description: Identifies the highest-spending identified customer in every country by observed historical revenue using partitioned window ranking (not predictive CLV/LTV).
WITH customer_country_rev AS (
    SELECT
        t.country,
        c.customer_id,
        COUNT(DISTINCT t.invoice_no) AS total_orders,
        SUM(t.quantity) AS total_units,
        ROUND(SUM(t.line_revenue), 2) AS historical_revenue,
        ROW_NUMBER() OVER (
            PARTITION BY t.country
            ORDER BY SUM(t.line_revenue) DESC, c.customer_id ASC
        ) AS country_rank
    FROM transactions t
    JOIN customers c ON t.customer_id = c.customer_id
    WHERE t.is_non_product = 0
    GROUP BY t.country, c.customer_id
)
SELECT
    country,
    customer_id,
    total_orders,
    total_units,
    historical_revenue,
    ROUND(historical_revenue / NULLIF(total_orders, 0), 2) AS avg_order_value
FROM customer_country_rev
WHERE country_rank = 1
ORDER BY historical_revenue DESC;

-- @id: repeat_vs_onetime
-- @title: Repeat vs. One-Time Customer Revenue Contribution
-- @category: Customers
-- @concepts: CTE, GROUP BY, Conditional Aggregation, Window Functions
-- @description: Compares identified customers with 2+ distinct orders against one-time buyers across customer share, revenue share, and average historical revenue (not predictive CLV/LTV).
WITH cust_orders AS (
    SELECT
        customer_id,
        COUNT(DISTINCT invoice_no) AS order_count,
        ROUND(SUM(line_revenue), 2) AS total_revenue,
        SUM(quantity) AS total_units
    FROM transactions
    WHERE customer_id IS NOT NULL
      AND is_non_product = 0
    GROUP BY customer_id
),
bucketed AS (
    SELECT
        CASE WHEN order_count >= 2 THEN 'Repeat Customers' ELSE 'One-Time Customers' END AS customer_type,
        COUNT(*) AS customer_count,
        ROUND(SUM(total_revenue), 2) AS total_revenue,
        SUM(order_count) AS total_orders,
        SUM(total_units) AS total_units
    FROM cust_orders
    GROUP BY customer_type
)
SELECT
    customer_type,
    customer_count,
    ROUND(100.0 * customer_count / NULLIF(SUM(customer_count) OVER (), 0), 2) AS customer_share_pct,
    total_orders,
    total_revenue,
    ROUND(100.0 * total_revenue / NULLIF(SUM(total_revenue) OVER (), 0), 2) AS revenue_share_pct,
    ROUND(total_revenue / NULLIF(customer_count, 0), 2) AS avg_historical_revenue,
    ROUND(total_revenue / NULLIF(total_orders, 0), 2) AS avg_order_value
FROM bucketed
ORDER BY total_revenue DESC;

-- @id: sql_cohort_retention
-- @title: Monthly Customer Cohort Retention (SQL-Native)
-- @category: Retention & Cohorts
-- @concepts: Multi-CTE, JOIN, Date Arithmetic
-- @description: Computes active retained customers and retention percentage by acquisition cohort and months elapsed since first valid purchase.
WITH customer_cohorts AS (
    SELECT
        customer_id,
        MIN(invoice_month) AS cohort_month
    FROM transactions
    WHERE customer_id IS NOT NULL
      AND is_non_product = 0
    GROUP BY customer_id
),
cohort_activity AS (
    SELECT
        cc.cohort_month,
        (CAST(SUBSTR(t.invoice_month, 1, 4) AS INTEGER) - CAST(SUBSTR(cc.cohort_month, 1, 4) AS INTEGER)) * 12
        + (CAST(SUBSTR(t.invoice_month, 6, 2) AS INTEGER) - CAST(SUBSTR(cc.cohort_month, 6, 2) AS INTEGER)) AS cohort_index,
        COUNT(DISTINCT t.customer_id) AS active_customers,
        ROUND(SUM(t.line_revenue), 2) AS cohort_revenue
    FROM transactions t
    JOIN customer_cohorts cc ON t.customer_id = cc.customer_id
    WHERE t.is_non_product = 0
    GROUP BY cc.cohort_month, cohort_index
),
cohort_sizes AS (
    SELECT
        cohort_month,
        active_customers AS cohort_size
    FROM cohort_activity
    WHERE cohort_index = 0
)
SELECT
    ca.cohort_month,
    ca.cohort_index,
    cs.cohort_size,
    ca.active_customers,
    ROUND(100.0 * ca.active_customers / NULLIF(cs.cohort_size, 0), 2) AS retention_pct,
    ca.cohort_revenue
FROM cohort_activity ca
JOIN cohort_sizes cs ON ca.cohort_month = cs.cohort_month
ORDER BY ca.cohort_month, ca.cohort_index;

-- @id: cancellations_and_returns
-- @title: Product-Only Cancelled Invoices ('C'-Prefix Credit Memos) by Country
-- @category: Data Quality & Adjustments
-- @concepts: CTE, GROUP BY, Conditional Aggregation, JOIN
-- @description: Summarizes quarantined 'C'-prefixed cancelled invoices from excluded_transactions using the same product-only scope as valid_sales (excludes non-product codes such as AMAZONFEE, M, POST, CRUK, and BANK CHARGES). UCI does not distinguish cancellations from physical product returns.
WITH cancelled AS (
    SELECT
        COALESCE(e.country, 'Unknown') AS country,
        COUNT(DISTINCT e.invoice_no) AS cancelled_invoices,
        COUNT(*) AS cancelled_lines,
        SUM(ABS(e.quantity)) AS cancelled_units,
        ROUND(SUM(e.abs_line_value), 2) AS cancelled_value
    FROM excluded_transactions e
    LEFT JOIN products p ON e.stock_code = p.stock_code
    WHERE e.exclusion_reason = 'cancelled_invoice'
      AND COALESCE(p.is_non_product, 0) = 0
    GROUP BY COALESCE(e.country, 'Unknown')
),
valid_sales AS (
    SELECT
        country,
        COUNT(DISTINCT invoice_no) AS valid_invoices,
        ROUND(SUM(line_revenue), 2) AS valid_revenue
    FROM transactions
    WHERE is_non_product = 0
    GROUP BY country
)
SELECT
    c.country,
    c.cancelled_invoices,
    COALESCE(v.valid_invoices, 0) AS valid_invoices,
    c.cancelled_lines,
    c.cancelled_units,
    c.cancelled_value,
    ROUND(
        100.0 * c.cancelled_value / NULLIF(COALESCE(v.valid_revenue, 0) + c.cancelled_value, 0),
        2
    ) AS cancelled_value_share_pct
FROM cancelled c
LEFT JOIN valid_sales v ON c.country = v.country
ORDER BY c.cancelled_value DESC;

-- @id: rfm_segment_summary
-- @title: RFM Customer Segment Value Breakdown
-- @category: Customers
-- @concepts: JOIN, GROUP BY, Window Functions (SUM OVER)
-- @description: Joins the materialized customer_rfm snapshot table with customers to measure each segment's share of base and revenue.
SELECT
    r.segment,
    COUNT(*) AS customer_count,
    ROUND(100.0 * COUNT(*) / NULLIF(SUM(COUNT(*)) OVER (), 0), 2) AS customer_share_pct,
    ROUND(SUM(r.monetary_value), 2) AS total_revenue,
    ROUND(100.0 * SUM(r.monetary_value) / NULLIF(SUM(SUM(r.monetary_value)) OVER (), 0), 2) AS revenue_share_pct,
    ROUND(AVG(r.recency_days), 1) AS avg_recency_days,
    ROUND(AVG(r.frequency_orders), 2) AS avg_frequency_orders,
    ROUND(AVG(r.monetary_value), 2) AS avg_monetary_value
FROM customer_rfm r
JOIN customers c ON r.customer_id = c.customer_id
GROUP BY r.segment
ORDER BY total_revenue DESC;

-- @id: guest_vs_identified_revenue
-- @title: Guest vs. Identified Customer Revenue Split
-- @category: Customers
-- @concepts: GROUP BY, Conditional Aggregation, Window Functions
-- @description: Compares valid product transactions with and without CustomerID (guests contribute to revenue/orders but are excluded from RFM and cohorts).
SELECT
    CASE WHEN is_guest = 1 THEN 'Guest (No CustomerID)' ELSE 'Identified Customer' END AS customer_scope,
    COUNT(*) AS line_items,
    COUNT(DISTINCT invoice_no) AS distinct_orders,
    COUNT(DISTINCT customer_id) AS identified_customers,
    SUM(quantity) AS units_sold,
    ROUND(SUM(line_revenue), 2) AS revenue,
    ROUND(100.0 * SUM(line_revenue) / NULLIF(SUM(SUM(line_revenue)) OVER (), 0), 2) AS revenue_share_pct
FROM transactions
WHERE is_non_product = 0
GROUP BY is_guest
ORDER BY revenue DESC;

-- @id: hourly_order_patterns
-- @title: Order & Revenue Patterns by Hour of Day
-- @category: Revenue & Trends
-- @concepts: GROUP BY, Aggregation, Window Functions
-- @description: Aggregates distinct invoices and revenue by hour_of_day (0-23) across valid product sales to reveal peak purchasing hours.
SELECT
    hour_of_day,
    COUNT(DISTINCT invoice_no) AS distinct_orders,
    ROUND(SUM(line_revenue), 2) AS revenue,
    SUM(quantity) AS units_sold,
    ROUND(SUM(line_revenue) / NULLIF(COUNT(DISTINCT invoice_no), 0), 2) AS avg_order_value
FROM transactions
WHERE is_non_product = 0
GROUP BY hour_of_day
ORDER BY hour_of_day ASC;

-- @id: exclusion_reason_audit
-- @title: Data-Quality Exclusion Breakdown
-- @category: Data Quality & Adjustments
-- @concepts: GROUP BY, Conditional Aggregation, Window Functions
-- @description: Audits all quarantined rows in excluded_transactions grouped by mutually exclusive exclusion_reason priority categories.
SELECT
    exclusion_reason,
    COUNT(*) AS row_count,
    COUNT(DISTINCT invoice_no) AS distinct_invoices,
    SUM(ABS(quantity)) AS abs_units,
    ROUND(SUM(abs_line_value), 2) AS abs_value,
    ROUND(100.0 * COUNT(*) / NULLIF(SUM(COUNT(*)) OVER (), 0), 2) AS share_of_excluded_pct
FROM excluded_transactions
GROUP BY exclusion_reason
ORDER BY row_count DESC;
