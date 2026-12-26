-- ============================================================================
-- Zippto Night Owl Experiment: 12 Business Questions (SQLite)
-- ============================================================================

-- Q1: How many delivered orders are there after cleaning (all 16 weeks)?
SELECT COUNT(*) AS delivered_orders_all_16_weeks
FROM orders_delivered_clean;

-- Q2: Net GMV (GMV minus refunds) by city since launch, ranked highest to lowest.
SELECT
    RANK() OVER (ORDER BY SUM(net_gmv) DESC) AS city_rank,
    city,
    COUNT(*) AS orders,
    ROUND(SUM(gmv), 2) AS gross_gmv,
    ROUND(SUM(refund_amount), 2) AS refunded_gmv,
    ROUND(SUM(net_gmv), 2) AS net_gmv
FROM orders_delivered_clean
WHERE is_post_launch = 1
GROUP BY city
ORDER BY net_gmv DESC;

-- Q3: Percentage share of orders since launch that are night orders (00:00-04:00 IST).
SELECT
    SUM(CASE WHEN is_night = 1 THEN 1 ELSE 0 END) AS night_orders,
    COUNT(*) AS total_orders_since_launch,
    ROUND(100.0 * SUM(CASE WHEN is_night = 1 THEN 1 ELSE 0 END) / COUNT(*), 4) AS night_share_pct
FROM orders_delivered_clean
WHERE is_post_launch = 1;

-- Q4: Average order value (GMV) of night and day orders since launch.
SELECT
    day_night,
    COUNT(*) AS orders,
    ROUND(AVG(gmv), 2) AS avg_order_value_gmv
FROM orders_delivered_clean
WHERE is_post_launch = 1
GROUP BY day_night
ORDER BY day_night DESC;

-- Q5: On-time delivery % (delivered <= promised minutes) for night and day since launch.
SELECT
    day_night,
    COUNT(*) AS orders,
    SUM(is_on_time) AS on_time_orders,
    ROUND(100.0 * SUM(is_on_time) / COUNT(*), 4) AS on_time_pct
FROM orders_delivered_clean
WHERE is_post_launch = 1
GROUP BY day_night
ORDER BY day_night DESC;

-- Q6: Contribution margin per order for night and day since launch
--     (including ALL night-enabled store-nights, even zero-order store-nights).
WITH order_agg AS (
    SELECT
        day_night,
        COUNT(*) AS orders,
        SUM(net_revenue) AS total_net_revenue,
        SUM(rider_cost_per_order) AS total_rider_cost,
        SUM(packaging_cost) AS total_packaging_cost
    FROM orders_delivered_clean
    WHERE is_post_launch = 1
    GROUP BY day_night
),
store_night_cost AS (
    SELECT SUM(night_store_cost_inr) AS total_night_store_cost
    FROM store_nights_sql
)
SELECT
    oa.day_night,
    oa.orders,
    ROUND(oa.total_net_revenue / oa.orders, 2) AS avg_net_revenue,
    ROUND(oa.total_rider_cost / oa.orders, 2) AS avg_rider_cost,
    ROUND(oa.total_packaging_cost / oa.orders, 2) AS avg_packaging_cost,
    ROUND(
        CASE WHEN oa.day_night = 'Night' THEN snc.total_night_store_cost / oa.orders ELSE 0.0 END,
        2
    ) AS avg_night_store_cost,
    ROUND(
        (oa.total_net_revenue - oa.total_rider_cost - oa.total_packaging_cost
         - CASE WHEN oa.day_night = 'Night' THEN snc.total_night_store_cost ELSE 0.0 END),
        2
    ) AS total_contribution_margin,
    ROUND(
        (oa.total_net_revenue - oa.total_rider_cost - oa.total_packaging_cost
         - CASE WHEN oa.day_night = 'Night' THEN snc.total_night_store_cost ELSE 0.0 END) / oa.orders,
        2
    ) AS cm_per_order
FROM order_agg oa
CROSS JOIN store_night_cost snc
ORDER BY oa.day_night DESC;

-- Q7: Which city has the most negative contribution margin per night order?
WITH city_night_orders AS (
    SELECT
        city,
        COUNT(*) AS night_orders,
        SUM(net_revenue) AS net_revenue,
        SUM(rider_cost_per_order) AS rider_cost,
        SUM(packaging_cost) AS packaging_cost
    FROM orders_delivered_clean
    WHERE is_post_launch = 1 AND is_night = 1
    GROUP BY city
),
city_store_nights AS (
    SELECT
        city,
        COUNT(*) AS store_nights,
        SUM(night_store_cost_inr) AS night_store_cost
    FROM store_nights_sql
    GROUP BY city
)
SELECT
    cno.city,
    cno.night_orders,
    csn.store_nights,
    ROUND(cno.net_revenue - cno.rider_cost - cno.packaging_cost - csn.night_store_cost, 2) AS total_night_cm,
    ROUND((cno.net_revenue - cno.rider_cost - cno.packaging_cost - csn.night_store_cost) / cno.night_orders, 2) AS cm_per_night_order
FROM city_night_orders cno
JOIN city_store_nights csn ON cno.city = csn.city
ORDER BY cm_per_night_order ASC;

-- Q8: Night repeat rate: % of customers with >=1 night order since launch who placed >=2.
WITH cust_night AS (
    SELECT
        customer_id,
        COUNT(*) AS night_orders
    FROM orders_delivered_clean
    WHERE is_post_launch = 1 AND is_night = 1
    GROUP BY customer_id
)
SELECT
    COUNT(*) AS night_customers,
    SUM(CASE WHEN night_orders >= 2 THEN 1 ELSE 0 END) AS repeat_night_customers,
    ROUND(100.0 * SUM(CASE WHEN night_orders >= 2 THEN 1 ELSE 0 END) / COUNT(*), 4) AS night_repeat_rate_pct
FROM cust_night;

-- Q9: Refund rate (refunded GMV as % of GMV) for night and day orders since launch.
SELECT
    day_night,
    COUNT(*) AS orders,
    SUM(has_refund) AS refunded_orders,
    ROUND(SUM(gmv), 2) AS gross_gmv,
    ROUND(SUM(refund_amount), 2) AS refunded_gmv,
    ROUND(100.0 * SUM(refund_amount) / SUM(gmv), 4) AS refund_rate_pct
FROM orders_delivered_clean
WHERE is_post_launch = 1
GROUP BY day_night
ORDER BY day_night DESC;

-- Q10: Number of duplicate order rows removed (total deduplicated by order_id).
SELECT
    (SELECT COUNT(*) FROM raw_orders) - (SELECT COUNT(*) FROM orders_dedup) AS duplicate_rows_removed;

-- Q11: Number of raw rows with timestamps stamped in UTC.
SELECT COUNT(*) AS raw_utc_rows
FROM raw_orders
WHERE source_system = 'legacy_pos' OR created_at LIKE '%Z';

-- Q12: Experiment: night orders per assigned user in free_delivery vs control since launch, and % lift.
WITH user_level AS (
    SELECT
        e.customer_id,
        e.experiment_group,
        COALESCE(SUM(CASE WHEN o.is_post_launch = 1 AND o.is_night = 1 THEN 1 ELSE 0 END), 0) AS night_orders
    FROM raw_experiment_assignment e
    LEFT JOIN orders_delivered_clean o
        ON e.customer_id = o.customer_id
    GROUP BY e.customer_id, e.experiment_group
),
grp AS (
    SELECT
        experiment_group,
        COUNT(*) AS assigned_users,
        SUM(night_orders) AS total_night_orders,
        1.0 * SUM(night_orders) / COUNT(*) AS night_orders_per_user
    FROM user_level
    GROUP BY experiment_group
)
SELECT
    g.experiment_group,
    g.assigned_users,
    g.total_night_orders,
    ROUND(g.night_orders_per_user, 6) AS night_orders_per_assigned_user,
    ROUND(
        100.0 * (
            (SELECT night_orders_per_user FROM grp WHERE experiment_group = 'free_delivery')
            / (SELECT night_orders_per_user FROM grp WHERE experiment_group = 'control')
            - 1.0
        ),
        4
    ) AS pct_lift_vs_control
FROM grp g
ORDER BY g.experiment_group DESC;
