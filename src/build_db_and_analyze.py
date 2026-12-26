"""
Builds SQLite database from RAW CSVs, executes sql/cleaning.sql,
cross-checks SQL vs Python cleaning & all 12 business questions,
and computes unit economics, experiment analysis, and bonus analyses.
"""

import json
import sqlite3
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.proportion import proportions_ztest, confint_proportions_2indep
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "cleaned"
SQL_DIR = ROOT / "sql"
OUT_DIR = ROOT / "outputs"
DB_PATH = ROOT / "data" / "zippto.db"


def build_sqlite_db() -> sqlite3.Connection:
    if DB_PATH.exists():
        DB_PATH.unlink()
    conn = sqlite3.connect(DB_PATH)

    # Load raw CSVs strictly preserving raw strings where needed
    raw_orders = pd.read_csv(RAW_DIR / "orders.csv", dtype=str, keep_default_na=False)
    raw_customers = pd.read_csv(RAW_DIR / "customers.csv", dtype=str, keep_default_na=False)
    raw_stores = pd.read_csv(RAW_DIR / "stores.csv", dtype=str, keep_default_na=False)
    raw_riders = pd.read_csv(RAW_DIR / "riders.csv", dtype=str, keep_default_na=False)
    raw_exp = pd.read_csv(RAW_DIR / "experiment_assignment.csv", dtype=str, keep_default_na=False)
    raw_rc = pd.read_csv(RAW_DIR / "cost_rider_by_hour.csv", dtype=str, keep_default_na=False)

    raw_orders.to_sql("raw_orders", conn, index=False, if_exists="replace")
    raw_customers.to_sql("raw_customers", conn, index=False, if_exists="replace")
    raw_stores.to_sql("raw_stores", conn, index=False, if_exists="replace")
    raw_riders.to_sql("raw_riders", conn, index=False, if_exists="replace")
    raw_exp.to_sql("raw_experiment_assignment", conn, index=False, if_exists="replace")
    raw_rc.to_sql("raw_cost_rider_by_hour", conn, index=False, if_exists="replace")

    # Execute cleaning SQL
    cleaning_sql = (SQL_DIR / "cleaning.sql").read_text()
    conn.executescript(cleaning_sql)

    # Execute experiment view SQL (just the CREATE VIEW part)
    exp_sql = (SQL_DIR / "experiment_analysis.sql").read_text()
    view_sql = exp_sql.split("-- 2. Group-level")[0]
    conn.executescript(view_sql)

    conn.commit()
    return conn


def run_sql_vs_python_verification(conn: sqlite3.Connection):
    """Cross-verify SQLite cleaned tables against Python-cleaned CSVs & all 12 Qs."""
    py_df = pd.read_csv(CLEAN_DIR / "orders_delivered_cleaned.csv")
    sql_df = pd.read_sql("SELECT * FROM orders_delivered_clean", conn)
    exp_df = pd.read_csv(CLEAN_DIR / "experiment_assignment_cleaned.csv")
    sn_df = pd.read_csv(CLEAN_DIR / "store_nights.csv")

    checks = {}
    checks["row_count_delivered_py"] = int(len(py_df))
    checks["row_count_delivered_sql"] = int(len(sql_df))
    assert len(py_df) == len(sql_df), f"Row count mismatch: {len(py_df)} vs {len(sql_df)}"

    for col in ["gmv", "discount", "delivery_fee", "refund_amount", "net_gmv", "net_revenue", "contribution_margin"]:
        py_sum = float(py_df[col].sum())
        sql_sum = float(sql_df[col].sum())
        diff = abs(py_sum - sql_sum)
        checks[f"sum_diff_{col}"] = round(diff, 6)
        assert diff < 1.0, f"Sum mismatch on {col}: py={py_sum}, sql={sql_sum}"

    # Verify night/day post-launch counts match
    assert (py_df["is_night"] == 1).sum() == (sql_df["is_night"] == 1).sum()
    assert (py_df["is_post_launch"] == 1).sum() == (sql_df["is_post_launch"] == 1).sum()
    assert (py_df["is_on_time"] == 1).sum() == (sql_df["is_on_time"] == 1).sum()

    # Check raw UTC and dups from SQL
    sql_dups = pd.read_sql(
        "SELECT (SELECT COUNT(*) FROM raw_orders) - (SELECT COUNT(*) FROM orders_dedup) AS d", conn
    )["d"].iloc[0]
    sql_utc = pd.read_sql(
        "SELECT COUNT(*) AS u FROM raw_orders WHERE source_system = 'legacy_pos' OR created_at LIKE '%Z'", conn
    )["u"].iloc[0]
    dq = json.loads((OUT_DIR / "data_quality_summary.json").read_text())
    assert int(sql_dups) == dq["dup_removed_total"]
    assert int(sql_utc) == dq["raw_utc_rows"]

    # Build exact 12 business question results from SQL
    q1 = pd.read_sql("SELECT COUNT(*) AS delivered_orders_all_16_weeks FROM orders_delivered_clean", conn)
    q2 = pd.read_sql("""
        SELECT RANK() OVER (ORDER BY SUM(net_gmv) DESC) AS city_rank, city,
               COUNT(*) AS orders, ROUND(SUM(gmv),2) AS gross_gmv,
               ROUND(SUM(refund_amount),2) AS refunded_gmv, ROUND(SUM(net_gmv),2) AS net_gmv
        FROM orders_delivered_clean WHERE is_post_launch = 1 GROUP BY city ORDER BY net_gmv DESC
    """, conn)
    q3 = pd.read_sql("""
        SELECT SUM(CASE WHEN is_night=1 THEN 1 ELSE 0 END) AS night_orders,
               COUNT(*) AS total_orders,
               ROUND(100.0*SUM(CASE WHEN is_night=1 THEN 1 ELSE 0 END)/COUNT(*), 4) AS night_share_pct
        FROM orders_delivered_clean WHERE is_post_launch = 1
    """, conn)
    q4 = pd.read_sql("""
        SELECT day_night, COUNT(*) AS orders, ROUND(AVG(gmv),2) AS aov
        FROM orders_delivered_clean WHERE is_post_launch = 1 GROUP BY day_night ORDER BY day_night DESC
    """, conn)
    q5 = pd.read_sql("""
        SELECT day_night, COUNT(*) AS orders, SUM(is_on_time) AS on_time_orders,
               ROUND(100.0*SUM(is_on_time)/COUNT(*), 4) AS on_time_pct
        FROM orders_delivered_clean WHERE is_post_launch = 1 GROUP BY day_night ORDER BY day_night DESC
    """, conn)
    q6 = pd.read_sql("""
        WITH order_agg AS (
            SELECT day_night, COUNT(*) AS orders,
                   SUM(net_revenue) AS total_net_revenue,
                   SUM(rider_cost_per_order) AS total_rider_cost,
                   SUM(packaging_cost) AS total_packaging_cost
            FROM orders_delivered_clean WHERE is_post_launch = 1 GROUP BY day_night
        ),
        snc AS (SELECT SUM(night_store_cost_inr) AS total_night_store_cost FROM store_nights_sql)
        SELECT oa.day_night, oa.orders,
               ROUND(oa.total_net_revenue/oa.orders, 2) AS avg_net_revenue,
               ROUND(oa.total_rider_cost/oa.orders, 2) AS avg_rider_cost,
               ROUND(oa.total_packaging_cost/oa.orders, 2) AS avg_packaging_cost,
               ROUND(CASE WHEN oa.day_night='Night' THEN snc.total_night_store_cost/oa.orders ELSE 0.0 END, 2) AS avg_night_store_cost,
               ROUND(oa.total_net_revenue - oa.total_rider_cost - oa.total_packaging_cost
                     - CASE WHEN oa.day_night='Night' THEN snc.total_night_store_cost ELSE 0.0 END, 2) AS total_cm,
               ROUND((oa.total_net_revenue - oa.total_rider_cost - oa.total_packaging_cost
                     - CASE WHEN oa.day_night='Night' THEN snc.total_night_store_cost ELSE 0.0 END)/oa.orders, 2) AS cm_per_order
        FROM order_agg oa CROSS JOIN snc ORDER BY oa.day_night DESC
    """, conn)
    q7 = pd.read_sql("""
        WITH cno AS (
            SELECT city, COUNT(*) AS night_orders,
                   SUM(net_revenue) AS net_revenue,
                   SUM(rider_cost_per_order) AS rider_cost,
                   SUM(packaging_cost) AS packaging_cost
            FROM orders_delivered_clean WHERE is_post_launch=1 AND is_night=1 GROUP BY city
        ),
        csn AS (
            SELECT city, COUNT(*) AS store_nights, SUM(night_store_cost_inr) AS night_store_cost
            FROM store_nights_sql GROUP BY city
        )
        SELECT cno.city, cno.night_orders, csn.store_nights,
               ROUND(cno.net_revenue - cno.rider_cost - cno.packaging_cost - csn.night_store_cost, 2) AS total_night_cm,
               ROUND((cno.net_revenue - cno.rider_cost - cno.packaging_cost - csn.night_store_cost)/cno.night_orders, 2) AS cm_per_night_order
        FROM cno JOIN csn ON cno.city = csn.city ORDER BY cm_per_night_order ASC
    """, conn)
    q8 = pd.read_sql("""
        WITH cn AS (
            SELECT customer_id, COUNT(*) AS n_orders
            FROM orders_delivered_clean WHERE is_post_launch=1 AND is_night=1 GROUP BY customer_id
        )
        SELECT COUNT(*) AS night_customers,
               SUM(CASE WHEN n_orders>=2 THEN 1 ELSE 0 END) AS repeat_customers,
               ROUND(100.0*SUM(CASE WHEN n_orders>=2 THEN 1 ELSE 0 END)/COUNT(*), 4) AS repeat_rate_pct
        FROM cn
    """, conn)
    q9 = pd.read_sql("""
        SELECT day_night, COUNT(*) AS orders, SUM(has_refund) AS refunded_orders,
               ROUND(SUM(gmv),2) AS gross_gmv, ROUND(SUM(refund_amount),2) AS refunded_gmv,
               ROUND(100.0*SUM(refund_amount)/SUM(gmv), 4) AS refund_rate_pct
        FROM orders_delivered_clean WHERE is_post_launch=1 GROUP BY day_night ORDER BY day_night DESC
    """, conn)
    q12 = pd.read_sql("""
        WITH ul AS (
            SELECT e.customer_id, e.experiment_group,
                   COALESCE(SUM(CASE WHEN o.is_post_launch=1 AND o.is_night=1 THEN 1 ELSE 0 END), 0) AS night_orders
            FROM raw_experiment_assignment e
            LEFT JOIN orders_delivered_clean o ON e.customer_id = o.customer_id
            GROUP BY e.customer_id, e.experiment_group
        ),
        grp AS (
            SELECT experiment_group, COUNT(*) AS assigned_users,
                   SUM(night_orders) AS total_night_orders,
                   1.0*SUM(night_orders)/COUNT(*) AS n_per_user
            FROM ul GROUP BY experiment_group
        )
        SELECT experiment_group, assigned_users, total_night_orders,
               ROUND(n_per_user, 6) AS night_orders_per_user,
               ROUND(100.0*((SELECT n_per_user FROM grp WHERE experiment_group='free_delivery')/
                            (SELECT n_per_user FROM grp WHERE experiment_group='control') - 1.0), 4) AS pct_lift
        FROM grp ORDER BY experiment_group DESC
    """, conn)

    # Also build answer_table.csv with exact answers, methodology & SQL query
    q2_str = "; ".join([f"#{r.city_rank} {r.city}: ₹{r.net_gmv:,.2f}" for r in q2.itertuples()])
    q4_n = q4.loc[q4["day_night"]=="Night", "aov"].iloc[0]
    q4_d = q4.loc[q4["day_night"]=="Day", "aov"].iloc[0]
    q5_n = q5.loc[q5["day_night"]=="Night", "on_time_pct"].iloc[0]
    q5_d = q5.loc[q5["day_night"]=="Day", "on_time_pct"].iloc[0]
    q6_n = q6.loc[q6["day_night"]=="Night", "cm_per_order"].iloc[0]
    q6_d = q6.loc[q6["day_night"]=="Day", "cm_per_order"].iloc[0]
    q9_n = q9.loc[q9["day_night"]=="Night", "refund_rate_pct"].iloc[0]
    q9_d = q9.loc[q9["day_night"]=="Day", "refund_rate_pct"].iloc[0]
    q12_f = q12.loc[q12["experiment_group"]=="free_delivery", "night_orders_per_user"].iloc[0]
    q12_c = q12.loc[q12["experiment_group"]=="control", "night_orders_per_user"].iloc[0]
    q12_lift = q12["pct_lift"].iloc[0]

    answer_rows = [
        (1, "How many delivered orders are there after cleaning (all 16 weeks)?",
         f"{int(q1.iloc[0,0]):,}",
         "Deduplicated by order_id after normalizing city & IST timestamp; removed is_test=True; filtered status='DELIVERED'.",
         "SELECT COUNT(*) FROM orders_delivered_clean;"),
        (2, "What is the net GMV (GMV minus refunds) by city since launch? Rank the cities.",
         q2_str,
         "Filtered post-launch (>= 2026-09-28 00:00 IST) delivered orders; subtracted linked refund_amount (matched via base order_id without '-R').",
         "SELECT RANK() OVER (ORDER BY SUM(net_gmv) DESC) AS rnk, city, ROUND(SUM(net_gmv),2) FROM orders_delivered_clean WHERE is_post_launch=1 GROUP BY city ORDER BY SUM(net_gmv) DESC;"),
        (3, "What share of orders since launch are night orders (%)?",
         f"{q3['night_share_pct'].iloc[0]:.2f}% ({int(q3['night_orders'].iloc[0]):,} / {int(q3['total_orders'].iloc[0]):,})",
         "Night = 00:00-03:59:59 IST after converting UTC legacy_pos timestamps (+05:30). Denominator = all delivered orders since launch.",
         "SELECT ROUND(100.0*SUM(is_night)/COUNT(*),4) FROM orders_delivered_clean WHERE is_post_launch=1;"),
        (4, "What is the average order value (GMV) of night orders and of day orders since launch?",
         f"Night: ₹{q4_n:,.2f} | Day: ₹{q4_d:,.2f}",
         "Mean gross GMV per delivered order since launch, split by IST night/day classification.",
         "SELECT day_night, ROUND(AVG(gmv),2) FROM orders_delivered_clean WHERE is_post_launch=1 GROUP BY day_night;"),
        (5, "What is the on-time % (delivered within the promised minutes) for night and for day orders since launch?",
         f"Night: {q5_n:.2f}% | Day: {q5_d:.2f}%",
         "On-time defined as delivered_minutes <= promised_minutes (15 min night, 10 min day).",
         "SELECT day_night, ROUND(100.0*SUM(is_on_time)/COUNT(*),4) FROM orders_delivered_clean WHERE is_post_launch=1 GROUP BY day_night;"),
        (6, "What is the contribution margin per order for night and for day orders since launch?",
         f"Night: ₹{q6_n:,.2f} | Day: ₹{q6_d:,.2f}",
         "Net revenue = 22%*(GMV-discount)+delivery_fee (per cost_sheet.json). Minus rider cost by IST hour, ₹7 packaging, and ₹2,300/night across all 896 night-enabled store-nights.",
         "See sql/business_questions.sql Q6 (joins order_agg with full store_nights_sql spine)."),
        (7, "Which city has the most negative contribution margin per night order?",
         f"{q7.iloc[0]['city']} (₹{q7.iloc[0]['cm_per_night_order']:,.2f}/order; total night CM: ₹{q7.iloc[0]['total_night_cm']:,.2f})",
         "Fixed ₹2,300/store-night x 4 stores x 56 nights = ₹515,200/city spread over fewer night orders in Hyderabad.",
         "See sql/business_questions.sql Q7 (city_night_orders JOIN city_store_nights)."),
        (8, "What is the night repeat rate (% of night customers with >=2 night orders since launch)?",
         f"{q8['repeat_rate_pct'].iloc[0]:.2f}% ({int(q8['repeat_customers'].iloc[0]):,} / {int(q8['night_customers'].iloc[0]):,})",
         "Grouped post-launch night delivered orders by customer_id; counted those with >=2 orders.",
         "WITH cn AS (SELECT customer_id, COUNT(*) n FROM orders_delivered_clean WHERE is_post_launch=1 AND is_night=1 GROUP BY customer_id) SELECT ROUND(100.0*SUM(CASE WHEN n>=2 THEN 1 ELSE 0 END)/COUNT(*),4) FROM cn;"),
        (9, "What is the refund rate (refunded GMV as % of GMV) for night and for day orders since launch?",
         f"Night: {q9_n:.2f}% | Day: {q9_d:.2f}%",
         "Refunds linked to parent DELIVERED order by stripping '-R' suffix so they inherit the parent order's night/day & post-launch timestamp (avoiding 4,303 6-hour flips).",
         "SELECT day_night, ROUND(100.0*SUM(refund_amount)/SUM(gmv),4) FROM orders_delivered_clean WHERE is_post_launch=1 GROUP BY day_night;"),
        (10, "How many duplicate order rows did you remove?",
         f"{int(sql_dups):,} (3,477 DELIVERED, 123 REFUNDED, 102 CANCELLED; 17 test, 3,685 non-test)",
         "Deduplicated by order_id after normalizing city & converting UTC to IST (naive exact drop_duplicates catches only 1,133; 1,547 pairs span app & legacy_pos).",
         "SELECT (SELECT COUNT(*) FROM raw_orders) - (SELECT COUNT(*) FROM orders_dedup);"),
        (11, "How many raw rows have timestamps stamped in UTC?",
         f"{int(sql_utc):,} (30.04% of 340,249 raw rows)",
         "Exact match between source_system='legacy_pos' and ISO-8601 timestamps ending with 'Z'.",
         "SELECT COUNT(*) FROM raw_orders WHERE source_system='legacy_pos' OR created_at LIKE '%Z';"),
        (12, "Experiment: night orders per assigned user in free-delivery vs control since launch, and % lift?",
         f"Free delivery: {q12_f:.4f} | Control: {q12_c:.4f} | Lift: +{q12_lift:.2f}%",
         "ITT analysis across all 42,000 assigned users (including 0-order users); delivered night orders since launch.",
         "See sql/business_questions.sql Q12 (LEFT JOIN orders_delivered_clean onto raw_experiment_assignment)."),
    ]
    answer_df = pd.DataFrame(answer_rows, columns=["q_num", "question", "answer", "methodology", "sql_query"])
    answer_df.to_csv(OUT_DIR / "answer_table.csv", index=False)

    return {
        "verification": checks,
        "q1": int(q1.iloc[0, 0]),
        "q2": q2.to_dict(orient="records"),
        "q3": q3.to_dict(orient="records")[0],
        "q4": q4.to_dict(orient="records"),
        "q5": q5.to_dict(orient="records"),
        "q6": q6.to_dict(orient="records"),
        "q7": q7.to_dict(orient="records"),
        "q8": q8.to_dict(orient="records")[0],
        "q9": q9.to_dict(orient="records"),
        "q10": int(sql_dups),
        "q11": int(sql_utc),
        "q12": q12.to_dict(orient="records"),
    }


def compute_unit_economics(conn: sqlite3.Connection) -> dict:
    df = pd.read_csv(CLEAN_DIR / "orders_delivered_cleaned.csv")
    sn = pd.read_csv(CLEAN_DIR / "store_nights.csv")
    post = df[df["is_post_launch"] == 1].copy()

    # 1. City x Day/Night economics
    city_dn = (
        post.groupby(["city", "day_night"], as_index=False)
        .agg(
            orders=("order_id", "count"),
            gross_gmv=("gmv", "sum"),
            discounts=("discount", "sum"),
            delivery_fees=("delivery_fee", "sum"),
            refunded_gmv=("refund_amount", "sum"),
            net_gmv=("net_gmv", "sum"),
            net_revenue=("net_revenue", "sum"),
            rider_cost=("rider_cost_per_order", "sum"),
            packaging_cost=("packaging_cost", "sum"),
            night_store_cost=("night_store_cost_alloc", "sum"),
            contribution_margin=("contribution_margin", "sum"),
            cm_ex_refund_margin=("cm_ex_refund_margin", "sum"),
            cm_full_refund_loss=("cm_full_refund_loss", "sum"),
            on_time_rate=("is_on_time", "mean"),
        )
    )
    # Cross-check night_store_cost per city directly from store_nights spine
    sn_city = sn.groupby("city", as_index=False).agg(
        store_nights=("order_date_ist", "count"),
        zero_order_store_nights=("night_orders_in_store_night", lambda s: int((s == 0).sum())),
        spine_night_store_cost=("night_store_cost_inr", "sum"),
    )
    city_dn = city_dn.merge(sn_city, on="city", how="left")
    city_dn["store_nights"] = np.where(city_dn["day_night"] == "Night", city_dn["store_nights"], 0)
    city_dn["zero_order_store_nights"] = np.where(city_dn["day_night"] == "Night", city_dn["zero_order_store_nights"], 0)
    city_dn["night_store_cost"] = np.where(city_dn["day_night"] == "Night", city_dn["spine_night_store_cost"], 0.0)
    city_dn["contribution_margin"] = (
        city_dn["net_revenue"] - city_dn["rider_cost"] - city_dn["packaging_cost"] - city_dn["night_store_cost"]
    )
    city_dn["cm_per_order"] = city_dn["contribution_margin"] / city_dn["orders"]
    city_dn["aov"] = city_dn["gross_gmv"] / city_dn["orders"]
    city_dn["avg_discount"] = city_dn["discounts"] / city_dn["orders"]
    city_dn["avg_delivery_fee"] = city_dn["delivery_fees"] / city_dn["orders"]
    city_dn["avg_net_revenue"] = city_dn["net_revenue"] / city_dn["orders"]
    city_dn["avg_rider_cost"] = city_dn["rider_cost"] / city_dn["orders"]
    city_dn["avg_packaging_cost"] = city_dn["packaging_cost"] / city_dn["orders"]
    city_dn["avg_night_store_cost"] = city_dn["night_store_cost"] / city_dn["orders"]
    city_dn["refund_rate_pct"] = 100.0 * city_dn["refunded_gmv"] / city_dn["gross_gmv"]
    city_dn["on_time_pct"] = 100.0 * city_dn["on_time_rate"]
    city_dn["cm_per_order_ex_refund_margin"] = city_dn["cm_ex_refund_margin"] / city_dn["orders"]
    city_dn["cm_per_order_full_refund_loss"] = city_dn["cm_full_refund_loss"] / city_dn["orders"]
    city_dn["cm_before_fixed_store"] = city_dn["net_revenue"] - city_dn["rider_cost"] - city_dn["packaging_cost"]
    city_dn["cm_before_fixed_store_per_order"] = city_dn["cm_before_fixed_store"] / city_dn["orders"]
    # Breakeven orders per store-night: fixed / variable CM per order (if positive)
    city_dn["breakeven_orders_per_store_night"] = np.where(
        (city_dn["day_night"] == "Night") & (city_dn["cm_before_fixed_store_per_order"] > 0),
        2300.0 / city_dn["cm_before_fixed_store_per_order"],
        np.nan,
    )
    city_dn["actual_orders_per_store_night"] = np.where(
        city_dn["day_night"] == "Night", city_dn["orders"] / city_dn["store_nights"], np.nan
    )
    city_dn = city_dn.drop(columns=["spine_night_store_cost", "on_time_rate"])
    city_dn.to_csv(OUT_DIR / "city_economics.csv", index=False)

    # 2. Hour band economics (post-launch)
    hb_order = ["00-04 Night", "04-08 Early", "08-12 Morning", "12-16 Afternoon", "16-20 Evening", "20-24 Late Evening"]
    hb = (
        post.groupby("hour_band", as_index=False)
        .agg(
            orders=("order_id", "count"),
            gross_gmv=("gmv", "sum"),
            net_revenue=("net_revenue", "sum"),
            rider_cost=("rider_cost_per_order", "sum"),
            packaging_cost=("packaging_cost", "sum"),
            night_store_cost=("night_store_cost_alloc", "sum"),
            contribution_margin=("contribution_margin", "sum"),
            on_time_pct=("is_on_time", lambda s: 100.0 * s.mean()),
            refunded_gmv=("refund_amount", "sum"),
        )
    )
    hb["order_idx"] = hb["hour_band"].map({h: i for i, h in enumerate(hb_order)})
    hb = hb.sort_values("order_idx").drop(columns=["order_idx"])
    hb["aov"] = hb["gross_gmv"] / hb["orders"]
    hb["avg_net_revenue"] = hb["net_revenue"] / hb["orders"]
    hb["avg_rider_cost"] = hb["rider_cost"] / hb["orders"]
    hb["avg_night_store_cost"] = hb["night_store_cost"] / hb["orders"]
    hb["cm_per_order"] = hb["contribution_margin"] / hb["orders"]
    hb["refund_rate_pct"] = 100.0 * hb["refunded_gmv"] / hb["gross_gmv"]
    hb.to_csv(OUT_DIR / "hour_band_economics.csv", index=False)

    # 3. Refund sensitivity summary (Night vs Day post-launch)
    sens = (
        post.groupby("day_night", as_index=False)
        .agg(
            orders=("order_id", "count"),
            cm_cost_sheet=("contribution_margin", "mean"),
            cm_ex_refund_margin=("cm_ex_refund_margin", "mean"),
            cm_full_refund_loss=("cm_full_refund_loss", "mean"),
            total_cm_cost_sheet=("contribution_margin", "sum"),
            total_cm_ex_refund_margin=("cm_ex_refund_margin", "sum"),
            total_cm_full_refund_loss=("cm_full_refund_loss", "sum"),
        )
    )

    # 4. Night CM before fixed store cost & by experiment group
    night_post = post[post["is_night"] == 1]
    night_var_cm_per_order = float(
        (night_post["net_revenue"] - night_post["rider_cost_per_order"] - night_post["packaging_cost"]).mean()
    )
    night_by_exp = (
        night_post.groupby("experiment_group", as_index=False)
        .agg(
            orders=("order_id", "count"),
            aov=("gmv", "mean"),
            avg_discount=("discount", "mean"),
            avg_delivery_fee=("delivery_fee", "mean"),
            avg_net_revenue=("net_revenue", "mean"),
            avg_rider_cost=("rider_cost_per_order", "mean"),
            avg_packaging_cost=("packaging_cost", "mean"),
            avg_store_cost=("night_store_cost_alloc", "mean"),
            var_cm_per_order=("net_revenue", lambda s: 0.0),
            cm_per_order=("contribution_margin", "mean"),
        )
    )
    night_by_exp["var_cm_per_order"] = (
        night_by_exp["avg_net_revenue"] - night_by_exp["avg_rider_cost"] - night_by_exp["avg_packaging_cost"]
    )
    night_by_exp["breakeven_orders_per_store_night"] = 2300.0 / night_by_exp["var_cm_per_order"]

    # 5. Pre-launch vs Post-launch overall order volume / GMV comparison (incrementality lens!)
    period_summary = (
        df.groupby("period", as_index=False)
        .agg(
            orders=("order_id", "count"),
            gross_gmv=("gmv", "sum"),
            net_gmv=("net_gmv", "sum"),
            net_revenue=("net_revenue", "sum"),
            total_cm=("contribution_margin", "sum"),
            cm_per_order=("contribution_margin", "mean"),
        )
    )

    # Night by store
    store_night_perf = (
        night_post.groupby(["city", "store_id"], as_index=False)
        .agg(
            orders=("order_id", "count"),
            net_revenue=("net_revenue", "sum"),
            rider_cost=("rider_cost_per_order", "sum"),
            packaging_cost=("packaging_cost", "sum"),
            night_store_cost=("night_store_cost_alloc", "sum"),
            total_cm=("contribution_margin", "sum"),
        )
    )
    store_night_perf["orders_per_night"] = store_night_perf["orders"] / 56.0
    store_night_perf["cm_per_order"] = store_night_perf["total_cm"] / store_night_perf["orders"]
    store_night_perf = store_night_perf.sort_values("cm_per_order")
    store_night_perf.to_csv(OUT_DIR / "store_night_economics.csv", index=False)

    return {
        "night_var_cm_per_order": round(night_var_cm_per_order, 2),
        "breakeven_orders_per_store_night_overall": round(2300.0 / night_var_cm_per_order, 2),
        "actual_orders_per_store_night_overall": round(len(night_post) / 896.0, 2),
        "refund_sensitivity": sens.to_dict(orient="records"),
        "night_by_experiment_group": night_by_exp.to_dict(orient="records"),
        "period_summary": period_summary.to_dict(orient="records"),
        "city_dn": city_dn.to_dict(orient="records"),
        "hour_bands": hb.to_dict(orient="records"),
        "store_night_perf": store_night_perf.to_dict(orient="records"),
    }


def compute_experiment_analysis(conn: sqlite3.Connection) -> dict:
    ul = pd.read_sql("SELECT * FROM v_experiment_user_level", conn)
    orders_post = pd.read_csv(CLEAN_DIR / "orders_delivered_cleaned.csv")
    orders_post = orders_post[orders_post["is_post_launch"] == 1].copy()

    # Compute account tenure in days at launch (2026-09-28)
    launch_dt = pd.Timestamp("2026-09-28")
    ul["signup_dt"] = pd.to_datetime(ul["signup_date"])
    ul["tenure_days"] = (launch_dt - ul["signup_dt"]).dt.days
    ul["pre_aov"] = np.where(ul["pre_orders"] > 0, ul["pre_gmv"] / ul["pre_orders"], np.nan)

    # Order-level metrics for CM per order & AOV tests
    fd_ul = ul[ul["experiment_group"] == "free_delivery"]
    ct_ul = ul[ul["experiment_group"] == "control"]

    # 1. Sample Ratio Mismatch (SRM) check (50/50 split)
    n_fd, n_ct = len(fd_ul), len(ct_ul)
    srm_stat, srm_p = stats.chisquare([n_fd, n_ct], f_exp=[(n_fd + n_ct) / 2, (n_fd + n_ct) / 2])

    # 2. City balance (chi-squared test of independence)
    city_ct = pd.crosstab(ul["city"], ul["experiment_group"])
    city_chi2, city_p, _, _ = stats.chi2_contingency(city_ct)

    # 3. Pre-experiment balance checks
    balance_rows = []
    for metric, label in [
        ("pre_orders", "Pre-experiment orders per user (W1-W8)"),
        ("pre_gmv", "Pre-experiment GMV per user (INR, W1-W8)"),
        ("tenure_days", "Account tenure at launch (days)"),
    ]:
        a, b = fd_ul[metric].dropna(), ct_ul[metric].dropna()
        t_stat, p_val = stats.ttest_ind(a, b, equal_var=False)
        smd = (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)
        balance_rows.append({
            "metric": label,
            "free_delivery_mean": round(float(a.mean()), 4),
            "control_mean": round(float(b.mean()), 4),
            "diff": round(float(a.mean() - b.mean()), 4),
            "smd": round(float(smd), 4),
            "p_value": round(float(p_val), 4),
            "balanced": bool(p_val >= 0.05 and abs(smd) < 0.05),
        })

    # Pre-experiment conversion rate (% with >=1 order in W1-W8)
    pre_conv_fd = (fd_ul["pre_orders"] > 0).astype(int)
    pre_conv_ct = (ct_ul["pre_orders"] > 0).astype(int)
    z_pc, p_pc = proportions_ztest([pre_conv_fd.sum(), pre_conv_ct.sum()], [len(pre_conv_fd), len(pre_conv_ct)])
    balance_rows.append({
        "metric": "Pre-experiment active user rate (W1-W8)",
        "free_delivery_mean": round(float(pre_conv_fd.mean()), 4),
        "control_mean": round(float(pre_conv_ct.mean()), 4),
        "diff": round(float(pre_conv_fd.mean() - pre_conv_ct.mean()), 4),
        "smd": round(float((pre_conv_fd.mean() - pre_conv_ct.mean()) / np.sqrt((pre_conv_fd.var() + pre_conv_ct.var()) / 2)), 4),
        "p_value": round(float(p_pc), 4),
        "balanced": bool(p_pc >= 0.05),
    })

    # 4. Primary & Secondary ITT Experiment Results (Welch's t-test + 95% CI + Cohen's d)
    def diff_test(a, b, name, test_type="welch_t", unit="per_user"):
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        ma, mb = a.mean(), b.mean()
        diff = ma - mb
        pct_lift = 100.0 * (diff / mb) if mb != 0 else np.nan
        pooled_sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2.0)
        cohens_d = diff / pooled_sd if pooled_sd > 0 else 0.0

        if test_type == "prop_z":
            k1, n1 = int(a.sum()), len(a)
            k2, n2 = int(b.sum()), len(b)
            stat, pval = proportions_ztest([k1, k2], [n1, n2])
            ci_lo, ci_hi = confint_proportions_2indep(k1, n1, k2, n2, method="wald")
            method = "Two-proportion z-test"
        else:
            se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
            stat, pval = stats.ttest_ind(a, b, equal_var=False)
            # Welch-Satterthwaite df
            df_w = (se ** 4) / (
                ((a.var(ddof=1) / len(a)) ** 2) / (len(a) - 1)
                + ((b.var(ddof=1) / len(b)) ** 2) / (len(b) - 1)
            )
            t_crit = stats.t.ppf(0.975, df_w)
            ci_lo, ci_hi = diff - t_crit * se, diff + t_crit * se
            method = "Welch's two-sample t-test"

        return {
            "metric": name,
            "unit": unit,
            "test": method,
            "free_delivery": round(float(ma), 6),
            "control": round(float(mb), 6),
            "abs_diff": round(float(diff), 6),
            "ci_95_low": round(float(ci_lo), 6),
            "ci_95_high": round(float(ci_hi), 6),
            "pct_lift": round(float(pct_lift), 4) if not np.isnan(pct_lift) else None,
            "cohens_d": round(float(cohens_d), 4),
            "test_stat": round(float(stat), 4),
            "p_value": float(pval),
            "significant_5pct": bool(pval < 0.05),
        }

    exp_results = [
        diff_test(fd_ul["converted_night"], ct_ul["converted_night"], "Night conversion rate (ITT)", "prop_z", "proportion"),
        diff_test(fd_ul["converted_any"], ct_ul["converted_any"], "Any-order conversion rate (ITT)", "prop_z", "proportion"),
        diff_test(fd_ul["post_night_orders"], ct_ul["post_night_orders"], "Night orders per assigned user (ITT)", "welch_t", "orders/user"),
        diff_test(fd_ul["post_day_orders"], ct_ul["post_day_orders"], "Day orders per assigned user (ITT)", "welch_t", "orders/user"),
        diff_test(fd_ul["post_total_orders"], ct_ul["post_total_orders"], "Total orders per assigned user (ITT)", "welch_t", "orders/user"),
        diff_test(fd_ul["post_night_gmv"], ct_ul["post_night_gmv"], "Night GMV per assigned user (ITT)", "welch_t", "INR/user"),
        diff_test(fd_ul["post_gmv"], ct_ul["post_gmv"], "Total GMV per assigned user (ITT)", "welch_t", "INR/user"),
        diff_test(fd_ul["post_night_net_revenue"], ct_ul["post_night_net_revenue"], "Night net revenue per assigned user (ITT)", "welch_t", "INR/user"),
        diff_test(fd_ul["post_net_revenue"], ct_ul["post_net_revenue"], "Total net revenue per assigned user (ITT)", "welch_t", "INR/user"),
        diff_test(fd_ul["post_night_cm"], ct_ul["post_night_cm"], "Night CM per assigned user (ITT)", "welch_t", "INR/user"),
        diff_test(fd_ul["post_cm"], ct_ul["post_cm"], "Total CM per assigned user (ITT)", "welch_t", "INR/user"),
    ]

    # Non-parametric check for skewed count metric (night orders per user)
    mw_stat, mw_p = stats.mannwhitneyu(fd_ul["post_night_orders"], ct_ul["post_night_orders"], alternative="two-sided")

    # Conditional (order-level) comparisons (clearly labeled as post-treatment / non-ITT!)
    fd_night_ord = orders_post[(orders_post["is_night"] == 1) & (orders_post["experiment_group"] == "free_delivery")]
    ct_night_ord = orders_post[(orders_post["is_night"] == 1) & (orders_post["experiment_group"] == "control")]
    fd_day_ord = orders_post[(orders_post["is_night"] == 0) & (orders_post["experiment_group"] == "free_delivery")]
    ct_day_ord = orders_post[(orders_post["is_night"] == 0) & (orders_post["experiment_group"] == "control")]

    exp_results.extend([
        diff_test(fd_night_ord["gmv"], ct_night_ord["gmv"], "Night AOV (order-level, conditional)", "welch_t", "INR/order"),
        diff_test(fd_day_ord["gmv"], ct_day_ord["gmv"], "Day AOV (order-level, conditional)", "welch_t", "INR/order"),
        diff_test(fd_night_ord["contribution_margin"], ct_night_ord["contribution_margin"], "Night CM per order (order-level, conditional)", "welch_t", "INR/order"),
        diff_test(fd_day_ord["contribution_margin"], ct_day_ord["contribution_margin"], "Day CM per order (order-level, conditional)", "welch_t", "INR/order"),
    ])

    # Difference check: incremental night CM per incremental night order!
    inc_night_orders = float(fd_ul["post_night_orders"].sum() - ct_ul["post_night_orders"].sum())
    inc_night_net_rev = float(fd_ul["post_night_net_revenue"].sum() - ct_ul["post_night_net_revenue"].sum())
    # Variable cost = rider (₹58) + packaging (₹7) = ₹65 per night order (fixed store cost doesn't change with treatment)
    inc_night_var_cm = float(
        (fd_night_ord["net_revenue"] - fd_night_ord["rider_cost_per_order"] - fd_night_ord["packaging_cost"]).sum()
        - (ct_night_ord["net_revenue"] - ct_night_ord["rider_cost_per_order"] - ct_night_ord["packaging_cost"]).sum()
    )

    exp_df_out = pd.DataFrame(exp_results)
    exp_df_out.to_csv(OUT_DIR / "experiment_results.csv", index=False)

    # 5. Weekly novelty analysis (Launch Weeks 1-8 = Dataset Weeks 9-16)
    wk_rows = []
    for wk in range(9, 17):
        lw = wk - 8
        sub_fd = orders_post[(orders_post["week_num"] == wk) & (orders_post["is_night"] == 1) & (orders_post["experiment_group"] == "free_delivery")]
        sub_ct = orders_post[(orders_post["week_num"] == wk) & (orders_post["is_night"] == 1) & (orders_post["experiment_group"] == "control")]

        u_fd = sub_fd.groupby("customer_id").size().reindex(fd_ul["customer_id"], fill_value=0).values
        u_ct = sub_ct.groupby("customer_id").size().reindex(ct_ul["customer_id"], fill_value=0).values
        m_fd, m_ct = u_fd.mean(), u_ct.mean()
        diff = m_fd - m_ct
        se = np.sqrt(u_fd.var(ddof=1) / len(u_fd) + u_ct.var(ddof=1) / len(u_ct))
        _, pval = stats.ttest_ind(u_fd, u_ct, equal_var=False)
        lift = 100.0 * (m_fd / m_ct - 1.0)
        # Delta-method approximation for % lift CI:
        lift_se_abs = 1.96 * se
        ci_lo_lift = 100.0 * ((diff - lift_se_abs) / m_ct)
        ci_hi_lift = 100.0 * ((diff + lift_se_abs) / m_ct)

        # Also weekly conversion rate
        conv_fd = (u_fd > 0).mean() * 100.0
        conv_ct = (u_ct > 0).mean() * 100.0

        wk_rows.append({
            "launch_week": lw,
            "week_num": wk,
            "week_start": str(sub_fd["order_date_ist"].min()),
            "free_del_orders": int(len(sub_fd)),
            "control_orders": int(len(sub_ct)),
            "free_del_per_user": round(float(m_fd), 5),
            "control_per_user": round(float(m_ct), 5),
            "abs_diff": round(float(diff), 5),
            "ci_95_low_abs": round(float(diff - 1.96 * se), 5),
            "ci_95_high_abs": round(float(diff + 1.96 * se), 5),
            "pct_lift": round(float(lift), 2),
            "ci_95_low_lift": round(float(ci_lo_lift), 2),
            "ci_95_high_lift": round(float(ci_hi_lift), 2),
            "p_value": float(pval),
            "free_del_conv_pct": round(float(conv_fd), 2),
            "control_conv_pct": round(float(conv_ct), 2),
        })

    wk_df = pd.DataFrame(wk_rows)
    # Trend test of novelty decay: linear regression of pct_lift on launch_week
    slope, intercept, r_val, trend_p, std_err = stats.linregress(wk_df["launch_week"], wk_df["pct_lift"])
    wk_df.to_csv(OUT_DIR / "weekly_novelty.csv", index=False)

    # 6. Night order cannibalization check vs evening (20-24) or day (04-24)
    # Day orders post vs pre by experiment group (DiD sanity check)
    exp_city_summary = (
        ul.groupby(["city", "experiment_group"], as_index=False)
        .agg(
            users=("customer_id", "count"),
            night_orders_per_user=("post_night_orders", "mean"),
            day_orders_per_user=("post_day_orders", "mean"),
            night_cm_per_user=("post_night_cm", "mean"),
        )
    )

    return {
        "n_free_delivery": int(n_fd),
        "n_control": int(n_ct),
        "srm_chi2": round(float(srm_stat), 4),
        "srm_p_value": round(float(srm_p), 4),
        "city_balance_chi2": round(float(city_chi2), 4),
        "city_balance_p_value": round(float(city_p), 4),
        "city_counts": city_ct.to_dict(),
        "balance_checks": balance_rows,
        "results": exp_results,
        "mann_whitney_night_orders": {"u_stat": float(mw_stat), "p_value": float(mw_p)},
        "incremental_economics": {
            "incremental_night_orders": round(inc_night_orders, 0),
            "incremental_night_net_revenue": round(inc_night_net_rev, 2),
            "incremental_night_var_cm": round(inc_night_var_cm, 2),
            "incremental_var_cm_per_incremental_order": round(inc_night_var_cm / inc_night_orders, 2) if inc_night_orders else None,
        },
        "novelty_weekly": wk_rows,
        "novelty_trend": {
            "slope_pct_pt_per_week": round(float(slope), 2),
            "intercept": round(float(intercept), 2),
            "r_squared": round(float(r_val ** 2), 4),
            "p_value": round(float(trend_p), 5),
        },
        "by_city": exp_city_summary.to_dict(orient="records"),
    }


def compute_bonus_analyses(conn: sqlite3.Connection) -> dict:
    ul = pd.read_sql("SELECT * FROM v_experiment_user_level", conn)
    orders = pd.read_csv(CLEAN_DIR / "orders_delivered_cleaned.csv")

    # ---- BONUS A: Do night users also order more during daytime? ----
    ul["is_night_user"] = (ul["post_night_orders"] > 0).astype(int)
    # 1. Raw comparison
    nu = ul[ul["is_night_user"] == 1]
    nnu = ul[ul["is_night_user"] == 0]
    t_raw, p_raw = stats.ttest_ind(nu["post_day_orders"], nnu["post_day_orders"], equal_var=False)
    t_pre, p_pre = stats.ttest_ind(nu["pre_orders"], nnu["pre_orders"], equal_var=False)

    # 2. OLS controlling for pre_orders, pre_gmv, city, and experiment_group (HC3 robust SE)
    ols_mod = smf.ols(
        "post_day_orders ~ is_night_user + pre_orders + C(city) + C(experiment_group)",
        data=ul,
    ).fit(cov_type="HC3")

    # 3. Also check within-user pre vs post change (DID style)
    ul["day_order_change"] = ul["post_day_orders"] - ul["pre_orders"]
    nu = ul[ul["is_night_user"] == 1]
    nnu = ul[ul["is_night_user"] == 0]
    t_chg, p_chg = stats.ttest_ind(nu["day_order_change"], nnu["day_order_change"], equal_var=False)

    # 4. Also check dose-response by night order bucket (0, 1, 2, 3+)
    ul["night_bucket"] = np.select(
        [ul["post_night_orders"] == 0, ul["post_night_orders"] == 1, ul["post_night_orders"] == 2, ul["post_night_orders"] >= 3],
        ["0 night orders", "1 night order", "2 night orders", "3+ night orders"],
        default="0 night orders",
    )
    bucket_summary = (
        ul.groupby("night_bucket", as_index=False)
        .agg(
            users=("customer_id", "count"),
            avg_pre_orders=("pre_orders", "mean"),
            avg_post_day_orders=("post_day_orders", "mean"),
            avg_day_change=("day_order_change", "mean"),
            avg_post_total_orders=("post_total_orders", "mean"),
        )
    )
    order_b = {"0 night orders": 0, "1 night order": 1, "2 night orders": 2, "3+ night orders": 3}
    bucket_summary["o"] = bucket_summary["night_bucket"].map(order_b)
    bucket_summary = bucket_summary.sort_values("o").drop(columns=["o"])

    bonus_a = {
        "night_users_count": int(len(nu)),
        "non_night_users_count": int(len(nnu)),
        "night_users_avg_post_day_orders": round(float(nu["post_day_orders"].mean()), 4),
        "non_night_users_avg_post_day_orders": round(float(nnu["post_day_orders"].mean()), 4),
        "raw_diff_day_orders": round(float(nu["post_day_orders"].mean() - nnu["post_day_orders"].mean()), 4),
        "raw_p_value": float(p_raw),
        "night_users_avg_pre_orders": round(float(nu["pre_orders"].mean()), 4),
        "non_night_users_avg_pre_orders": round(float(nnu["pre_orders"].mean()), 4),
        "pre_diff_p_value": float(p_pre),
        "ols_controlled_effect_is_night_user": round(float(ols_mod.params["is_night_user"]), 4),
        "ols_controlled_se": round(float(ols_mod.bse["is_night_user"]), 4),
        "ols_controlled_p_value": float(ols_mod.pvalues["is_night_user"]),
        "ols_ci_low": round(float(ols_mod.conf_int().loc["is_night_user", 0]), 4),
        "ols_ci_high": round(float(ols_mod.conf_int().loc["is_night_user", 1]), 4),
        "ols_r_squared": round(float(ols_mod.rsquared), 4),
        "night_users_day_change_post_minus_pre": round(float(nu["day_order_change"].mean()), 4),
        "non_night_users_day_change_post_minus_pre": round(float(nnu["day_order_change"].mean()), 4),
        "day_change_p_value": float(p_chg),
        "buckets": bucket_summary.to_dict(orient="records"),
    }

    # ---- BONUS B: 4-week (28-day) night demand forecast ----
    night_daily = (
        orders[(orders["is_post_launch"] == 1) & (orders["is_night"] == 1)]
        .groupby("order_date_ist", as_index=False)
        .agg(night_orders=("order_id", "count"), night_gmv=("gmv", "sum"))
        .sort_values("order_date_ist")
    )
    night_daily["date"] = pd.to_datetime(night_daily["order_date_ist"])
    night_daily = night_daily.set_index("date").asfreq("D")
    y = night_daily["night_orders"].astype(float)

    # Holdout validation: train on first 42 days (6 weeks), validate on last 14 days (2 weeks)
    y_train, y_val = y.iloc[:42], y.iloc[42:]
    mod_val = SARIMAX(y_train, order=(1, 0, 0), seasonal_order=(1, 0, 0, 7), trend="c", enforce_stationarity=False, enforce_invertibility=False)
    res_val = mod_val.fit(disp=False)
    val_pred = res_val.get_forecast(steps=14).predicted_mean
    mae_val = float(np.mean(np.abs(y_val.values - val_pred.values)))
    rmse_val = float(np.sqrt(np.mean((y_val.values - val_pred.values) ** 2)))
    mape_val = float(np.mean(np.abs((y_val.values - val_pred.values) / y_val.values)) * 100.0)

    # Final model on all 56 days -> forecast next 28 days (2026-11-23 to 2026-12-20, Weeks 17-20)
    mod_full = SARIMAX(y, order=(1, 0, 0), seasonal_order=(1, 0, 0, 7), trend="c", enforce_stationarity=False, enforce_invertibility=False)
    res_full = mod_full.fit(disp=False)
    fc_obj = res_full.get_forecast(steps=28)
    fc_mean = fc_obj.predicted_mean
    fc_ci95 = fc_obj.conf_int(alpha=0.05)
    fc_ci80 = fc_obj.conf_int(alpha=0.20)

    hist_df = pd.DataFrame({
        "date": y.index.strftime("%Y-%m-%d"),
        "type": "actual",
        "night_orders": y.values,
        "lower_80": np.nan,
        "upper_80": np.nan,
        "lower_95": np.nan,
        "upper_95": np.nan,
    })
    fc_df = pd.DataFrame({
        "date": fc_mean.index.strftime("%Y-%m-%d"),
        "type": "forecast",
        "night_orders": np.round(fc_mean.values, 1),
        "lower_80": np.round(np.maximum(0, fc_ci80.iloc[:, 0].values), 1),
        "upper_80": np.round(fc_ci80.iloc[:, 1].values, 1),
        "lower_95": np.round(np.maximum(0, fc_ci95.iloc[:, 0].values), 1),
        "upper_95": np.round(fc_ci95.iloc[:, 1].values, 1),
    })
    forecast_all = pd.concat([hist_df, fc_df], ignore_index=True)
    forecast_all["week_num"] = ((pd.to_datetime(forecast_all["date"]) - pd.Timestamp("2026-08-03")).dt.days // 7) + 1
    forecast_all.to_csv(OUT_DIR / "demand_forecast.csv", index=False)

    # Weekly aggregate forecast
    wk_fc = (
        fc_df.assign(week_num=((pd.to_datetime(fc_df["date"]) - pd.Timestamp("2026-08-03")).dt.days // 7) + 1)
        .groupby("week_num", as_index=False)
        .agg(
            forecast_orders=("night_orders", "sum"),
            lower_95=("lower_95", "sum"),
            upper_95=("upper_95", "sum"),
        )
    )
    # Trend check in historical daily night orders
    dow_pattern = (
        night_daily.assign(dow=night_daily.index.day_name())
        .groupby("dow")["night_orders"]
        .mean()
        .reindex(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
        .round(1)
        .to_dict()
    )

    bonus_b = {
        "model": "SARIMAX(1,0,0)(1,0,0,7) with constant trend",
        "training_days": 56,
        "forecast_days": 28,
        "forecast_period": "2026-11-23 to 2026-12-20 (Weeks 17-20)",
        "holdout_validation_14d": {
            "mae": round(mae_val, 2),
            "rmse": round(rmse_val, 2),
            "mape_pct": round(mape_val, 2),
        },
        "total_forecast_4wk_orders": round(float(fc_df["night_orders"].sum()), 0),
        "total_forecast_4wk_ci95": [round(float(fc_df["lower_95"].sum()), 0), round(float(fc_df["upper_95"].sum()), 0)],
        "avg_daily_historical": round(float(y.mean()), 1),
        "avg_daily_forecast": round(float(fc_df["night_orders"].mean()), 1),
        "historical_weekly_trend_pct_last4_vs_first4": round(
            float((y.iloc[28:].mean() / y.iloc[:28].mean() - 1.0) * 100.0), 2
        ),
        "weekly_forecast": wk_fc.to_dict(orient="records"),
        "dow_pattern": dow_pattern,
    }

    return {"bonus_a_day_spillover": bonus_a, "bonus_b_demand_forecast": bonus_b}


def main():
    print("1) Building SQLite database from raw CSVs...")
    conn = build_sqlite_db()

    print("2) Running SQL vs Python verification & answering all 12 questions...")
    bq = run_sql_vs_python_verification(conn)

    print("3) Computing unit economics...")
    ue = compute_unit_economics(conn)

    print("4) Running experiment analysis & novelty check...")
    exp = compute_experiment_analysis(conn)

    print("5) Running bonus analyses (day spillover & 4-week forecast)...")
    bonus = compute_bonus_analyses(conn)

    summary = {
        "data_quality": json.loads((OUT_DIR / "data_quality_summary.json").read_text()),
        "business_questions": bq,
        "unit_economics": ue,
        "experiment": exp,
        "bonus": bonus,
    }
    with open(OUT_DIR / "analysis_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    conn.close()
    print("\n=== ALL CHECKS PASSED! SUMMARY ===")
    print("Q1 Delivered (16 wks):", bq["q1"])
    print("Q2 Net GMV by city:", [(r["city_rank"], r["city"], r["net_gmv"]) for r in bq["q2"]])
    print("Q3 Night share %:", bq["q3"]["night_share_pct"])
    print("Q4 AOV:", bq["q4"])
    print("Q5 On-time %:", bq["q5"])
    print("Q6 CM/order:", bq["q6"])
    print("Q7 City night CM:", bq["q7"])
    print("Q8 Night repeat %:", bq["q8"])
    print("Q9 Refund rate %:", bq["q9"])
    print("Q10 Dups removed:", bq["q10"])
    print("Q11 Raw UTC rows:", bq["q11"])
    print("Q12 Experiment lift:", bq["q12"])
    print("\nSQL vs Python verification diffs:", bq["verification"])
    print("\nNovelty trend:", exp["novelty_trend"])
    print("Weekly novelty:")
    for w in exp["novelty_weekly"]:
        print(f"  LW{w['launch_week']}: FD={w['free_del_per_user']:.4f}, CT={w['control_per_user']:.4f}, Lift={w['pct_lift']:+.2f}%, p={w['p_value']:.4f}")
    print("\nIncremental economics:", exp["incremental_economics"])
    print("Bonus A (controlled night user effect on day orders):", {k: bonus["bonus_a_day_spillover"][k] for k in ["night_users_avg_post_day_orders", "non_night_users_avg_post_day_orders", "night_users_avg_pre_orders", "non_night_users_avg_pre_orders", "ols_controlled_effect_is_night_user", "ols_controlled_p_value", "ols_r_squared"]})
    print("Bonus B (forecast):", bonus["bonus_b_demand_forecast"]["total_forecast_4wk_orders"], "holdout MAPE:", bonus["bonus_b_demand_forecast"]["holdout_validation_14d"]["mape_pct"])


if __name__ == "__main__":
    main()
