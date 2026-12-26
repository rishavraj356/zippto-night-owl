-- ============================================================================
-- Zippto Night Owl Experiment: Randomization, ITT Metrics & Weekly Novelty SQL
-- ============================================================================

-- 1. User-level ITT table (ALL 42,000 assigned users, including 0-order users)
DROP VIEW IF EXISTS v_experiment_user_level;
CREATE VIEW v_experiment_user_level AS
SELECT
    e.customer_id,
    e.experiment_group,
    c.city,
    c.signup_date,
    -- Pre-experiment baseline (Weeks 1-8: 2026-08-03 to 2026-09-27)
    COALESCE(SUM(CASE WHEN o.is_post_launch = 0 THEN 1 ELSE 0 END), 0) AS pre_orders,
    COALESCE(SUM(CASE WHEN o.is_post_launch = 0 THEN o.gmv ELSE 0 END), 0) AS pre_gmv,
    -- Post-launch experiment period (Weeks 9-16: 2026-09-28 to 2026-11-22)
    COALESCE(SUM(CASE WHEN o.is_post_launch = 1 THEN 1 ELSE 0 END), 0) AS post_total_orders,
    COALESCE(SUM(CASE WHEN o.is_post_launch = 1 AND o.is_night = 1 THEN 1 ELSE 0 END), 0) AS post_night_orders,
    COALESCE(SUM(CASE WHEN o.is_post_launch = 1 AND o.is_night = 0 THEN 1 ELSE 0 END), 0) AS post_day_orders,
    CASE WHEN SUM(CASE WHEN o.is_post_launch = 1 AND o.is_night = 1 THEN 1 ELSE 0 END) > 0 THEN 1 ELSE 0 END AS converted_night,
    CASE WHEN SUM(CASE WHEN o.is_post_launch = 1 THEN 1 ELSE 0 END) > 0 THEN 1 ELSE 0 END AS converted_any,
    COALESCE(SUM(CASE WHEN o.is_post_launch = 1 THEN o.gmv ELSE 0 END), 0) AS post_gmv,
    COALESCE(SUM(CASE WHEN o.is_post_launch = 1 AND o.is_night = 1 THEN o.gmv ELSE 0 END), 0) AS post_night_gmv,
    COALESCE(SUM(CASE WHEN o.is_post_launch = 1 THEN o.net_revenue ELSE 0 END), 0) AS post_net_revenue,
    COALESCE(SUM(CASE WHEN o.is_post_launch = 1 AND o.is_night = 1 THEN o.net_revenue ELSE 0 END), 0) AS post_night_net_revenue,
    COALESCE(SUM(CASE WHEN o.is_post_launch = 1 THEN o.contribution_margin ELSE 0 END), 0) AS post_cm,
    COALESCE(SUM(CASE WHEN o.is_post_launch = 1 AND o.is_night = 1 THEN o.contribution_margin ELSE 0 END), 0) AS post_night_cm
FROM raw_experiment_assignment e
JOIN raw_customers c ON e.customer_id = c.customer_id
LEFT JOIN orders_delivered_clean o ON e.customer_id = o.customer_id
GROUP BY e.customer_id, e.experiment_group, c.city, c.signup_date;

-- 2. Group-level summary metrics
SELECT
    experiment_group,
    COUNT(*) AS assigned_users,
    ROUND(AVG(pre_orders), 4) AS pre_orders_per_user,
    ROUND(AVG(pre_gmv), 2) AS pre_gmv_per_user,
    ROUND(100.0 * AVG(converted_night), 2) AS night_conversion_pct,
    ROUND(AVG(post_total_orders), 4) AS total_orders_per_user,
    ROUND(AVG(post_night_orders), 4) AS night_orders_per_user,
    ROUND(AVG(post_day_orders), 4) AS day_orders_per_user,
    ROUND(SUM(post_night_gmv) / NULLIF(SUM(post_night_orders), 0), 2) AS night_aov,
    ROUND(AVG(post_net_revenue), 2) AS net_rev_per_user,
    ROUND(AVG(post_night_net_revenue), 2) AS night_net_rev_per_user,
    ROUND(AVG(post_cm), 2) AS total_cm_per_user,
    ROUND(AVG(post_night_cm), 2) AS night_cm_per_user,
    ROUND(SUM(post_night_cm) / NULLIF(SUM(post_night_orders), 0), 2) AS night_cm_per_order
FROM v_experiment_user_level
GROUP BY experiment_group;

-- 3. Weekly novelty check (Weeks 9-16: post-launch weeks 1-8)
WITH weekly_grp AS (
    SELECT
        o.week_num,
        o.week_num - 8 AS launch_week,
        o.experiment_group,
        COUNT(*) AS night_orders
    FROM orders_delivered_clean o
    WHERE o.is_post_launch = 1 AND o.is_night = 1
    GROUP BY o.week_num, o.experiment_group
),
assigned AS (
    SELECT experiment_group, COUNT(*) AS n_users
    FROM raw_experiment_assignment
    GROUP BY experiment_group
)
SELECT
    w.launch_week,
    w.week_num,
    MAX(CASE WHEN w.experiment_group = 'free_delivery' THEN 1.0 * w.night_orders / a.n_users END) AS free_del_per_user,
    MAX(CASE WHEN w.experiment_group = 'control' THEN 1.0 * w.night_orders / a.n_users END) AS control_per_user,
    MAX(CASE WHEN w.experiment_group = 'free_delivery' THEN w.night_orders END) AS free_del_orders,
    MAX(CASE WHEN w.experiment_group = 'control' THEN w.night_orders END) AS control_orders
FROM weekly_grp w
JOIN assigned a ON w.experiment_group = a.experiment_group
GROUP BY w.launch_week, w.week_num
ORDER BY w.launch_week;
