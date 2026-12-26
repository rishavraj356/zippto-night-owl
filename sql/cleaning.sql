-- ============================================================================
-- Zippto Night Owl Experiment: Data Cleaning SQL (SQLite)
-- ============================================================================
-- Transforms raw tables into cleaned analytical tables:
--   1. Normalizes 13 raw city spellings (trim + lowercase -> 4 canonical cities)
--   2. Converts mixed UTC ('legacy_pos', ISO-8601 'Z') and IST ('app') timestamps
--      to Asia/Kolkata (IST = UTC + 05:30)
--   3. Deduplicates duplicate order_id rows (3,702 removed vs 1,133 naive exact)
--   4. Excludes test orders (is_test = 1 / 'True', 900 unique orders)
--   5. Separates REFUNDED rows (negative GMV, '-R' suffix) and links them back
--      to parent DELIVERED orders so refunds inherit the parent order's IST
--      timestamp, night/day flag, and pre/post-launch period
--   6. Builds the complete store-night spine (16 night-enabled stores x 56 nights
--      = 896 store-nights) so zero-order store-nights are never dropped from cost
-- ============================================================================

DROP TABLE IF EXISTS orders_normalized;
CREATE TABLE orders_normalized AS
SELECT
    order_id,
    REPLACE(order_id, '-R', '') AS base_order_id,
    customer_id,
    store_id,
    rider_id,
    city AS city_raw,
    CASE LOWER(TRIM(city))
        WHEN 'bengaluru' THEN 'Bengaluru'
        WHEN 'bangalore' THEN 'Bengaluru'
        WHEN 'blr'       THEN 'Bengaluru'
        WHEN 'mumbai'    THEN 'Mumbai'
        WHEN 'bombay'    THEN 'Mumbai'
        WHEN 'mum'       THEN 'Mumbai'
        WHEN 'gurugram'  THEN 'Gurugram'
        WHEN 'gurgaon'   THEN 'Gurugram'
        WHEN 'ggn'       THEN 'Gurugram'
        WHEN 'hyderabad' THEN 'Hyderabad'
        WHEN 'hyd'       THEN 'Hyderabad'
        ELSE NULL
    END AS city,
    created_at AS created_at_raw,
    source_system,
    CASE
        WHEN source_system = 'legacy_pos' OR created_at LIKE '%Z'
            THEN datetime(REPLACE(REPLACE(created_at, 'T', ' '), 'Z', ''), '+330 minutes')
        ELSE datetime(created_at)
    END AS order_ts_ist,
    status,
    CAST(gmv AS REAL) AS gmv,
    CAST(discount AS REAL) AS discount,
    CAST(delivery_fee AS REAL) AS delivery_fee,
    COALESCE(NULLIF(TRIM(promo_code), ''), 'NONE') AS promo_code,
    CAST(promised_minutes AS INTEGER) AS promised_minutes,
    CASE WHEN delivered_minutes = '' OR delivered_minutes IS NULL THEN NULL
         ELSE CAST(delivered_minutes AS REAL) END AS delivered_minutes,
    CASE WHEN LOWER(CAST(is_test AS TEXT)) IN ('true', '1') THEN 1 ELSE 0 END AS is_test
FROM raw_orders;

-- Deduplicate deterministically by order_id (prefer 'app' IST row, then clean city spelling)
DROP TABLE IF EXISTS orders_dedup;
CREATE TABLE orders_dedup AS
WITH ranked AS (
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY order_id
            ORDER BY
                CASE WHEN source_system = 'app' THEN 0 ELSE 1 END,
                CASE WHEN city_raw IN ('Bengaluru','Mumbai','Gurugram','Hyderabad') THEN 0 ELSE 1 END
        ) AS rn
    FROM orders_normalized
)
SELECT
    order_id, base_order_id, customer_id, store_id, rider_id,
    city_raw, city, created_at_raw, source_system, order_ts_ist,
    DATE(order_ts_ist) AS order_date_ist,
    CAST(strftime('%H', order_ts_ist) AS INTEGER) AS order_hour_ist,
    CASE WHEN CAST(strftime('%H', order_ts_ist) AS INTEGER) BETWEEN 0 AND 3 THEN 1 ELSE 0 END AS is_night,
    CASE WHEN order_ts_ist >= '2026-09-28 00:00:00' THEN 1 ELSE 0 END AS is_post_launch,
    status, gmv, discount, delivery_fee, promo_code,
    promised_minutes, delivered_minutes, is_test
FROM ranked
WHERE rn = 1;

-- Remove test orders
DROP TABLE IF EXISTS orders_all_clean;
CREATE TABLE orders_all_clean AS
SELECT *
FROM orders_dedup
WHERE is_test = 0;

-- Separate refunds (negative rows linked to parent DELIVERED order via base_order_id)
DROP TABLE IF EXISTS refunds_clean;
CREATE TABLE refunds_clean AS
SELECT
    order_id AS refund_order_id,
    base_order_id,
    order_ts_ist AS refund_ts_ist,
    order_date_ist AS refund_date_ist,
    order_hour_ist AS refund_hour_ist,
    is_night AS refund_is_night,
    is_post_launch AS refund_is_post_launch,
    ROUND(-gmv, 2) AS refund_amount
FROM orders_all_clean
WHERE status = 'REFUNDED';

-- Complete store-night spine for night-enabled stores x post-launch nights (2026-09-28 to 2026-11-22)
DROP TABLE IF EXISTS store_nights_sql;
CREATE TABLE store_nights_sql AS
WITH RECURSIVE nights(order_date_ist) AS (
    SELECT '2026-09-28'
    UNION ALL
    SELECT DATE(order_date_ist, '+1 day')
    FROM nights
    WHERE order_date_ist < '2026-11-22'
),
night_orders AS (
    SELECT
        store_id,
        order_date_ist,
        COUNT(*) AS night_orders_count
    FROM orders_all_clean
    WHERE status = 'DELIVERED'
      AND is_post_launch = 1
      AND is_night = 1
    GROUP BY store_id, order_date_ist
)
SELECT
    s.store_id,
    s.city,
    n.order_date_ist,
    COALESCE(no.night_orders_count, 0) AS night_orders_count,
    2300.0 AS night_store_cost_inr
FROM raw_stores s
CROSS JOIN nights n
LEFT JOIN night_orders no
    ON s.store_id = no.store_id
   AND n.order_date_ist = no.order_date_ist
WHERE LOWER(CAST(s.night_enabled AS TEXT)) IN ('true', '1');

-- Final delivered orders enriched with refunds, dimensions, experiment group & unit economics
DROP TABLE IF EXISTS orders_delivered_clean;
CREATE TABLE orders_delivered_clean AS
SELECT
    o.order_id,
    o.customer_id,
    o.store_id,
    o.rider_id,
    o.city,
    o.order_ts_ist,
    o.order_date_ist,
    o.order_hour_ist,
    CASE WHEN o.is_night = 1 THEN 'Night' ELSE 'Day' END AS day_night,
    o.is_night,
    o.is_post_launch,
    CASE WHEN o.is_post_launch = 1 THEN 'Post-Launch' ELSE 'Pre-Launch' END AS period,
    CAST((julianday(o.order_date_ist) - julianday('2026-08-03')) / 7 AS INTEGER) + 1 AS week_num,
    CASE
        WHEN o.order_hour_ist BETWEEN 0 AND 3 THEN '00-04 Night'
        WHEN o.order_hour_ist BETWEEN 4 AND 7 THEN '04-08 Early'
        WHEN o.order_hour_ist BETWEEN 8 AND 11 THEN '08-12 Morning'
        WHEN o.order_hour_ist BETWEEN 12 AND 15 THEN '12-16 Afternoon'
        WHEN o.order_hour_ist BETWEEN 16 AND 19 THEN '16-20 Evening'
        ELSE '20-24 Late Evening'
    END AS hour_band,
    o.gmv,
    o.discount,
    o.delivery_fee,
    o.promo_code,
    o.promised_minutes,
    o.delivered_minutes,
    CASE WHEN o.delivered_minutes <= o.promised_minutes THEN 1 ELSE 0 END AS is_on_time,
    COALESCE(r.refund_amount, 0.0) AS refund_amount,
    CASE WHEN r.refund_amount IS NOT NULL THEN 1 ELSE 0 END AS has_refund,
    ROUND(o.gmv - COALESCE(r.refund_amount, 0.0), 2) AS net_gmv,
    e.experiment_group,
    s.night_enabled,
    rc.rider_cost_per_order,
    7.0 AS packaging_cost,
    CASE
        WHEN o.is_post_launch = 1 AND o.is_night = 1 AND sn.night_orders_count > 0
            THEN 2300.0 / sn.night_orders_count
        ELSE 0.0
    END AS night_store_cost_alloc,
    ROUND(0.22 * (o.gmv - o.discount) + o.delivery_fee, 4) AS net_revenue,
    ROUND(
        (0.22 * (o.gmv - o.discount) + o.delivery_fee)
        - rc.rider_cost_per_order
        - 7.0
        - CASE
            WHEN o.is_post_launch = 1 AND o.is_night = 1 AND sn.night_orders_count > 0
                THEN 2300.0 / sn.night_orders_count
            ELSE 0.0
          END,
        4
    ) AS contribution_margin
FROM orders_all_clean o
LEFT JOIN refunds_clean r
    ON o.order_id = r.base_order_id
LEFT JOIN raw_experiment_assignment e
    ON o.customer_id = e.customer_id
LEFT JOIN raw_stores s
    ON o.store_id = s.store_id
LEFT JOIN raw_cost_rider_by_hour rc
    ON o.order_hour_ist = CAST(rc.hour AS INTEGER)
LEFT JOIN store_nights_sql sn
    ON o.store_id = sn.store_id
   AND o.order_date_ist = sn.order_date_ist
WHERE o.status = 'DELIVERED';
