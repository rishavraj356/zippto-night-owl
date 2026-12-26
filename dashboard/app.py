"""
Zippto – Night Owl Experiment | Interactive Business Analytics Dashboard
Run locally:
    streamlit run dashboard/app.py
"""

import json
import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
CLEAN_DIR = ROOT / "data" / "cleaned"
OUT_DIR = ROOT / "outputs"
DB_PATH = ROOT / "data" / "zippto.db"

# Color palette — crisp, high-contrast executive palette
C_NIGHT = "#4F46E5"    # Indigo
C_DAY = "#0EA5E9"      # Sky blue
C_POS = "#10B981"      # Emerald
C_NEG = "#EF4444"      # Rose/Red
C_WARN = "#F59E0B"     # Amber
C_CTRL = "#64748B"     # Slate
C_FREE = "#7C3AED"     # Violet

st.set_page_config(
    page_title="Zippto Night Owl Analytics",
    page_icon="🦉",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
    .kpi-card {
        background: linear-gradient(135deg, #F8FAFC 0%, #FFFFFF 100%);
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 14px 16px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .kpi-label { font-size: 0.78rem; color: #64748B; font-weight: 600; text-transform: uppercase; letter-spacing: 0.03em; }
    .kpi-val { font-size: 1.45rem; color: #0F172A; font-weight: 700; margin-top: 4px; line-height: 1.2; }
    .kpi-sub { font-size: 0.75rem; color: #475569; margin-top: 3px; }
    .section-note {
        background: #EEF2FF;
        border-left: 4px solid #4F46E5;
        padding: 10px 14px;
        border-radius: 0 8px 8px 0;
        font-size: 0.88rem;
        color: #1E1B4B;
        margin-bottom: 12px;
    }
</style>
""", unsafe_allow_html=True)


def kpi_card(label: str, value: str, sub: str = ""):
    st.markdown(
        f'<div class="kpi-card"><div class="kpi-label">{label}</div>'
        f'<div class="kpi-val">{value}</div>'
        f'<div class="kpi-sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def fmt_inr(val: float, decimals: int = 0) -> str:
    if pd.isna(val):
        return "—"
    sign = "-" if val < 0 else ""
    av = abs(val)
    if av >= 1e7:
        return f"{sign}₹{av / 1e7:,.2f} Cr"
    if av >= 1e5:
        return f"{sign}₹{av / 1e5:,.2f} L"
    return f"{sign}₹{av:,.{decimals}f}"


@st.cache_data(show_spinner="Loading cleaned Zippto dataset...")
def load_data():
    pq = CLEAN_DIR / "orders_delivered_cleaned.parquet"
    if pq.exists():
        orders = pd.read_parquet(pq)
    else:
        orders = pd.read_csv(CLEAN_DIR / "orders_delivered_cleaned.csv")
    store_nights = pd.read_csv(CLEAN_DIR / "store_nights.csv")
    exp = pd.read_csv(CLEAN_DIR / "experiment_assignment_cleaned.csv")
    customers = pd.read_csv(CLEAN_DIR / "customers_cleaned.csv")
    forecast = pd.read_csv(OUT_DIR / "demand_forecast.csv") if (OUT_DIR / "demand_forecast.csv").exists() else pd.DataFrame()
    answers = pd.read_csv(OUT_DIR / "answer_table.csv") if (OUT_DIR / "answer_table.csv").exists() else pd.DataFrame()
    exp_res = pd.read_csv(OUT_DIR / "experiment_results.csv") if (OUT_DIR / "experiment_results.csv").exists() else pd.DataFrame()
    weekly_nov = pd.read_csv(OUT_DIR / "weekly_novelty.csv") if (OUT_DIR / "weekly_novelty.csv").exists() else pd.DataFrame()
    summary = json.loads((OUT_DIR / "analysis_summary.json").read_text()) if (OUT_DIR / "analysis_summary.json").exists() else {}
    return orders, store_nights, exp, customers, forecast, answers, exp_res, weekly_nov, summary


def is_safe_readonly_sql(query: str) -> tuple[bool, str]:
    """Allow strictly read-only SELECT / WITH queries."""
    cleaned = re.sub(r"--.*?$", "", query, flags=re.MULTILINE)
    cleaned = re.sub(r"/\*.*?\*/", "", cleaned, flags=re.DOTALL).strip()
    if not cleaned:
        return False, "Query is empty."
    if ";" in cleaned.rstrip(";"):
        return False, "Only a single SQL statement is allowed."
    first_word = cleaned.split()[0].upper()
    if first_word not in ("SELECT", "WITH"):
        return False, f"Only SELECT / WITH read-only queries are allowed (got {first_word})."
    forbidden = re.compile(
        r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX)\b",
        re.IGNORECASE,
    )
    m = forbidden.search(cleaned)
    if m:
        return False, f"Forbidden SQL keyword detected: {m.group(1).upper()}"
    return True, cleaned.rstrip(";")


def _run_duckdb_fallback(query: str) -> pd.DataFrame:
    """In-memory DuckDB fallback for Streamlit Cloud when data/zippto.db is absent."""
    import duckdb

    orders_pq = str(CLEAN_DIR / "orders_delivered_cleaned.parquet")
    sn_csv = str(CLEAN_DIR / "store_nights.csv")
    exp_csv = str(CLEAN_DIR / "experiment_assignment_cleaned.csv")
    cust_csv = str(CLEAN_DIR / "customers_cleaned.csv")
    dq_json = OUT_DIR / "data_quality_summary.json"
    dq = json.loads(dq_json.read_text()) if dq_json.exists() else {}

    con = duckdb.connect(database=":memory:")
    try:
        con.execute(f"CREATE VIEW orders_delivered_clean AS SELECT * FROM read_parquet('{orders_pq}')")
        con.execute(
            f"CREATE VIEW store_nights_sql AS "
            f"SELECT store_id, city, order_date_ist, night_orders_in_store_night AS night_orders_count, "
            f"night_store_cost_inr FROM read_csv_auto('{sn_csv}')"
        )
        con.execute(f"CREATE VIEW raw_experiment_assignment AS SELECT * FROM read_csv_auto('{exp_csv}')")
        con.execute(f"CREATE VIEW raw_customers AS SELECT * FROM read_csv_auto('{cust_csv}')")
        con.execute("""
            CREATE VIEW v_experiment_user_level AS
            SELECT
                e.customer_id,
                e.experiment_group,
                c.city,
                c.signup_date,
                COALESCE(SUM(CASE WHEN o.is_post_launch = 0 THEN 1 ELSE 0 END), 0) AS pre_orders,
                COALESCE(SUM(CASE WHEN o.is_post_launch = 0 THEN o.gmv ELSE 0 END), 0) AS pre_gmv,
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
            GROUP BY e.customer_id, e.experiment_group, c.city, c.signup_date
        """)
        # Lightweight audit views when raw_orders / orders_dedup aren't present on cloud
        if dq:
            raw_n = int(dq.get("raw_orders_rows", 0))
            dedup_n = int(dq.get("rows_after_dedup", 0))
            utc_n = int(dq.get("raw_utc_rows", 0))
            ist_n = int(dq.get("raw_ist_rows", 0))
            con.execute(f"CREATE TABLE raw_orders_audit (source_system VARCHAR, raw_rows BIGINT, share_pct DOUBLE)")
            con.execute(
                f"INSERT INTO raw_orders_audit VALUES "
                f"('app', {ist_n}, {round(100.0 * ist_n / raw_n, 2) if raw_n else 0}), "
                f"('legacy_pos', {utc_n}, {round(100.0 * utc_n / raw_n, 2) if raw_n else 0})"
            )
            con.execute(
                f"CREATE TABLE dedup_audit AS SELECT {raw_n} AS raw_rows, "
                f"{dedup_n} AS unique_order_ids, {raw_n - dedup_n} AS duplicate_rows_removed"
            )
        # Re-map raw_orders audit preset queries cleanly when SQLite DB is absent
        q_low = query.lower()
        if "raw_orders" in q_low and "orders_dedup" in q_low:
            query = "SELECT * FROM dedup_audit"
        elif "from raw_orders" in q_low and "source_system" in q_low:
            query = "SELECT source_system, raw_rows, share_pct FROM raw_orders_audit"
        return con.execute(query).df()
    finally:
        con.close()


def run_readonly_sql(query: str, force_duckdb: bool = False) -> pd.DataFrame:
    if not force_duckdb and DB_PATH.exists():
        conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
        try:
            return pd.read_sql_query(query, conn)
        finally:
            conn.close()
    return _run_duckdb_fallback(query)


def nl_to_sql(question: str) -> tuple[str, str]:
    """Rule-based natural-language to read-only SQLite mapper covering core analytical intents."""
    q = question.lower().strip()
    if any(k in q for k in ["duplicate", "dup"]):
        return (
            "Duplicates removed during cleaning (order_id deduplication)",
            "SELECT (SELECT COUNT(*) FROM raw_orders) AS raw_rows, "
            "(SELECT COUNT(*) FROM orders_dedup) AS unique_order_ids, "
            "(SELECT COUNT(*) FROM raw_orders) - (SELECT COUNT(*) FROM orders_dedup) AS duplicate_rows_removed;",
        )
    if "utc" in q or "timezone" in q or "legacy" in q:
        return (
            "Raw rows stamped in UTC (legacy_pos)",
            "SELECT source_system, COUNT(*) AS raw_rows, "
            "ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM raw_orders), 2) AS share_pct "
            "FROM raw_orders GROUP BY source_system;",
        )
    if any(k in q for k in ["experiment", "free delivery", "free_delivery", "control", "lift", "novelty"]):
        if "week" in q or "novelty" in q:
            return (
                "Weekly night orders per assigned user (Launch Weeks 1–8)",
                "WITH wg AS (SELECT week_num - 8 AS launch_week, experiment_group, COUNT(*) AS orders "
                "FROM orders_delivered_clean WHERE is_post_launch=1 AND is_night=1 GROUP BY week_num, experiment_group), "
                "au AS (SELECT experiment_group, COUNT(*) AS users FROM raw_experiment_assignment GROUP BY experiment_group) "
                "SELECT wg.launch_week, "
                "ROUND(MAX(CASE WHEN wg.experiment_group='free_delivery' THEN 1.0*wg.orders/au.users END), 5) AS free_del_per_user, "
                "ROUND(MAX(CASE WHEN wg.experiment_group='control' THEN 1.0*wg.orders/au.users END), 5) AS control_per_user, "
                "ROUND(100.0*(MAX(CASE WHEN wg.experiment_group='free_delivery' THEN 1.0*wg.orders/au.users END)/"
                "MAX(CASE WHEN wg.experiment_group='control' THEN 1.0*wg.orders/au.users END) - 1), 2) AS pct_lift "
                "FROM wg JOIN au ON wg.experiment_group=au.experiment_group GROUP BY wg.launch_week ORDER BY wg.launch_week;",
            )
        return (
            "Free-delivery vs Control ITT comparison (all 42,000 assigned users)",
            "SELECT experiment_group, COUNT(*) AS assigned_users, "
            "ROUND(100.0*AVG(converted_night), 2) AS night_conv_pct, "
            "ROUND(AVG(post_night_orders), 4) AS night_orders_per_user, "
            "ROUND(AVG(post_day_orders), 4) AS day_orders_per_user, "
            "ROUND(AVG(post_night_cm), 2) AS night_cm_per_user, "
            "ROUND(AVG(post_cm), 2) AS total_cm_per_user "
            "FROM v_experiment_user_level GROUP BY experiment_group;",
        )
    if "refund" in q:
        grp = "city, day_night" if "city" in q else "day_night"
        return (
            f"Refund rate (parent-linked) by {grp} since launch",
            f"SELECT {grp}, COUNT(*) AS orders, SUM(has_refund) AS refunded_orders, "
            "ROUND(SUM(gmv), 2) AS gross_gmv, ROUND(SUM(refund_amount), 2) AS refunded_gmv, "
            "ROUND(100.0 * SUM(refund_amount) / SUM(gmv), 2) AS refund_rate_pct "
            f"FROM orders_delivered_clean WHERE is_post_launch=1 GROUP BY {grp} ORDER BY refund_rate_pct DESC;",
        )
    if any(k in q for k in ["on-time", "ontime", "on time", "late", "delivery time", "sla"]):
        grp = "city, day_night" if "city" in q else "day_night"
        return (
            f"On-time delivery % by {grp} since launch",
            f"SELECT {grp}, COUNT(*) AS orders, "
            "ROUND(AVG(promised_minutes), 1) AS avg_promised_min, "
            "ROUND(AVG(delivered_minutes), 2) AS avg_delivered_min, "
            "ROUND(100.0 * SUM(is_on_time) / COUNT(*), 2) AS on_time_pct "
            f"FROM orders_delivered_clean WHERE is_post_launch=1 GROUP BY {grp} ORDER BY on_time_pct DESC;",
        )
    if "repeat" in q:
        return (
            "Night customer repeat rate since launch",
            "WITH cn AS (SELECT customer_id, COUNT(*) AS n_orders FROM orders_delivered_clean "
            "WHERE is_post_launch=1 AND is_night=1 GROUP BY customer_id) "
            "SELECT COUNT(*) AS night_customers, "
            "SUM(CASE WHEN n_orders >= 2 THEN 1 ELSE 0 END) AS repeat_customers, "
            "ROUND(100.0 * SUM(CASE WHEN n_orders >= 2 THEN 1 ELSE 0 END) / COUNT(*), 2) AS repeat_rate_pct FROM cn;",
        )
    if any(k in q for k in ["margin", "cm", "profit", "loss", "economics"]):
        if "city" in q:
            return (
                "Night contribution margin by city (incl. all store-nights)",
                "WITH cno AS (SELECT city, COUNT(*) AS night_orders, SUM(net_revenue) AS net_rev, "
                "SUM(rider_cost_per_order) AS rider_cost, SUM(packaging_cost) AS pkg_cost "
                "FROM orders_delivered_clean WHERE is_post_launch=1 AND is_night=1 GROUP BY city), "
                "csn AS (SELECT city, COUNT(*) AS store_nights, SUM(night_store_cost_inr) AS store_cost "
                "FROM store_nights_sql GROUP BY city) "
                "SELECT cno.city, cno.night_orders, csn.store_nights, "
                "ROUND(cno.net_rev - cno.rider_cost - cno.pkg_cost - csn.store_cost, 2) AS total_night_cm, "
                "ROUND((cno.net_rev - cno.rider_cost - cno.pkg_cost - csn.store_cost)/cno.night_orders, 2) AS cm_per_night_order "
                "FROM cno JOIN csn ON cno.city=csn.city ORDER BY cm_per_night_order ASC;",
            )
        if "hour" in q:
            return (
                "Contribution margin by hour band since launch",
                "SELECT hour_band, COUNT(*) AS orders, ROUND(AVG(gmv), 2) AS aov, "
                "ROUND(AVG(net_revenue), 2) AS avg_net_rev, ROUND(AVG(rider_cost_per_order), 2) AS avg_rider_cost, "
                "ROUND(AVG(night_store_cost_alloc), 2) AS avg_store_cost, "
                "ROUND(AVG(contribution_margin), 2) AS cm_per_order "
                "FROM orders_delivered_clean WHERE is_post_launch=1 GROUP BY hour_band ORDER BY hour_band;",
            )
        return (
            "Night vs Day contribution margin since launch",
            "WITH oa AS (SELECT day_night, COUNT(*) AS orders, SUM(net_revenue) AS net_rev, "
            "SUM(rider_cost_per_order) AS rider_cost, SUM(packaging_cost) AS pkg_cost "
            "FROM orders_delivered_clean WHERE is_post_launch=1 GROUP BY day_night), "
            "snc AS (SELECT SUM(night_store_cost_inr) AS store_cost FROM store_nights_sql) "
            "SELECT oa.day_night, oa.orders, ROUND(oa.net_rev/oa.orders, 2) AS avg_net_rev, "
            "ROUND(oa.rider_cost/oa.orders, 2) AS avg_rider_cost, ROUND(oa.pkg_cost/oa.orders, 2) AS avg_pkg, "
            "ROUND(CASE WHEN oa.day_night='Night' THEN snc.store_cost/oa.orders ELSE 0 END, 2) AS avg_store_cost, "
            "ROUND((oa.net_rev - oa.rider_cost - oa.pkg_cost - CASE WHEN oa.day_night='Night' THEN snc.store_cost ELSE 0 END)/oa.orders, 2) AS cm_per_order "
            "FROM oa CROSS JOIN snc ORDER BY oa.day_night DESC;",
        )
    if "hour" in q:
        return (
            "Delivered orders & GMV by hour of day (IST) since launch",
            "SELECT order_hour_ist AS hour_ist, day_night, COUNT(*) AS orders, "
            "ROUND(AVG(gmv), 2) AS aov, ROUND(SUM(net_gmv), 2) AS net_gmv "
            "FROM orders_delivered_clean WHERE is_post_launch=1 GROUP BY order_hour_ist, day_night ORDER BY order_hour_ist;",
        )
    if "city" in q and any(k in q for k in ["gmv", "revenue", "sales", "rank", "top"]):
        return (
            "Net GMV by city since launch (ranked)",
            "SELECT RANK() OVER (ORDER BY SUM(net_gmv) DESC) AS city_rank, city, "
            "COUNT(*) AS orders, ROUND(SUM(gmv), 2) AS gross_gmv, "
            "ROUND(SUM(refund_amount), 2) AS refunded_gmv, ROUND(SUM(net_gmv), 2) AS net_gmv "
            "FROM orders_delivered_clean WHERE is_post_launch=1 GROUP BY city ORDER BY net_gmv DESC;",
        )
    if "store" in q:
        return (
            "Night store performance (all 16 night-enabled stores)",
            "SELECT city, store_id, COUNT(*) AS night_orders, "
            "ROUND(COUNT(*)/56.0, 1) AS orders_per_night, "
            "ROUND(SUM(contribution_margin), 2) AS total_night_cm, "
            "ROUND(SUM(contribution_margin)/COUNT(*), 2) AS cm_per_order "
            "FROM orders_delivered_clean WHERE is_post_launch=1 AND is_night=1 "
            "GROUP BY city, store_id ORDER BY cm_per_order ASC;",
        )
    if any(k in q for k in ["aov", "average order", "basket"]):
        return (
            "Average order value (GMV) for night and day since launch",
            "SELECT day_night, COUNT(*) AS orders, ROUND(AVG(gmv), 2) AS aov_gmv, "
            "ROUND(AVG(discount), 2) AS avg_discount, ROUND(AVG(delivery_fee), 2) AS avg_delivery_fee "
            "FROM orders_delivered_clean WHERE is_post_launch=1 GROUP BY day_night ORDER BY day_night DESC;",
        )
    if "week" in q:
        return (
            "Weekly order volume & Net GMV across all 16 weeks",
            "SELECT week_num, period, day_night, COUNT(*) AS orders, "
            "ROUND(SUM(net_gmv), 2) AS net_gmv, ROUND(AVG(contribution_margin), 2) AS cm_per_order "
            "FROM orders_delivered_clean GROUP BY week_num, period, day_night ORDER BY week_num, day_night;",
        )
    return (
        "Summary of delivered orders by period and day/night",
        "SELECT period, day_night, COUNT(*) AS orders, ROUND(SUM(gmv), 2) AS gross_gmv, "
        "ROUND(SUM(net_gmv), 2) AS net_gmv, ROUND(AVG(gmv), 2) AS aov, "
        "ROUND(100.0*AVG(is_on_time), 2) AS on_time_pct "
        "FROM orders_delivered_clean GROUP BY period, day_night ORDER BY period, day_night DESC;",
    )


def main():
    orders, store_nights, exp, customers, forecast, answers, exp_res, weekly_nov, summary = load_data()

    # Header
    st.title("Zippto – Night Owl Experiment Dashboard")
    st.caption(
        "Midnight-to-4 AM (IST) grocery delivery viability & free-delivery experiment evaluation | "
        "16 weeks: 3 Aug – 22 Nov 2026 | Launch: 28 Sep 2026 (Week 9)"
    )

    # Sidebar Filters
    st.sidebar.header("Filters")
    period_choice = st.sidebar.radio(
        "Analysis Period",
        ["Post-Launch (W9–W16)", "All 16 Weeks (W1–W16)", "Pre-Launch (W1–W8)"],
        index=0,
    )
    all_cities = sorted(orders["city"].dropna().unique().tolist())
    sel_cities = st.sidebar.multiselect("City", all_cities, default=all_cities)

    hb_order = ["00-04 Night", "04-08 Early", "08-12 Morning", "12-16 Afternoon", "16-20 Evening", "20-24 Late Evening"]
    avail_hb = [h for h in hb_order if h in orders["hour_band"].unique()]
    sel_hb = st.sidebar.multiselect("Hour Band (IST)", avail_hb, default=avail_hb)

    if period_choice == "Post-Launch (W9–W16)":
        wk_min, wk_max = 9, 16
    elif period_choice == "Pre-Launch (W1–W8)":
        wk_min, wk_max = 1, 8
    else:
        wk_min, wk_max = 1, 16
    sel_weeks = st.sidebar.slider("Week Range", min_value=wk_min, max_value=wk_max, value=(wk_min, wk_max))

    all_groups = sorted(orders["experiment_group"].dropna().unique().tolist())
    sel_groups = st.sidebar.multiselect("Experiment Group", all_groups, default=all_groups)

    # Filter dataframe
    fdf = orders[
        orders["city"].isin(sel_cities)
        & orders["hour_band"].isin(sel_hb)
        & orders["week_num"].between(sel_weeks[0], sel_weeks[1])
        & orders["experiment_group"].isin(sel_groups)
    ].copy()

    if len(fdf) == 0:
        st.warning("No orders match the selected filters. Adjust filters in the sidebar.")
        return

    # Compute KPIs consistently (including zero-order store-nights when night band & post-launch included!)
    n_orders = len(fdf)
    gross_gmv = fdf["gmv"].sum()
    net_gmv = fdf["net_gmv"].sum()
    aov = fdf["gmv"].mean()
    on_time_pct = 100.0 * fdf["is_on_time"].mean()

    # Exact store-night cost from spine when night band is selected and post-launch weeks selected
    # Note: when filtering by experiment group, keep per-order allocated night store cost so free_delivery vs control isn't double-charged full store fixed cost!
    use_spine = (
        ("00-04 Night" in sel_hb)
        and (sel_weeks[1] >= 9)
        and (set(sel_groups) == set(all_groups))
    )
    if use_spine:
        post_start = pd.Timestamp("2026-08-03") + pd.Timedelta(days=7 * (max(sel_weeks[0], 9) - 1))
        post_end = pd.Timestamp("2026-08-03") + pd.Timedelta(days=7 * sel_weeks[1] - 1)
        sn_filt = store_nights[
            store_nights["city"].isin(sel_cities)
            & (pd.to_datetime(store_nights["order_date_ist"]) >= post_start)
            & (pd.to_datetime(store_nights["order_date_ist"]) <= post_end)
        ]
        total_store_cost = sn_filt["night_store_cost_inr"].sum()
        total_cm = (
            fdf["net_revenue"].sum()
            - fdf["rider_cost_per_order"].sum()
            - fdf["packaging_cost"].sum()
            - total_store_cost
        )
    else:
        total_cm = fdf["contribution_margin"].sum()

    cm_per_order = total_cm / n_orders
    cust_counts = fdf.groupby("customer_id").size()
    repeat_rate = 100.0 * (cust_counts >= 2).mean() if len(cust_counts) else 0.0
    refund_rate = 100.0 * fdf["refund_amount"].sum() / gross_gmv if gross_gmv > 0 else 0.0

    # 8 KPI Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Total Orders", f"{n_orders:,}", f"Filtered delivered orders ({sel_weeks[0]}–{sel_weeks[1]})")
    with c2:
        kpi_card("Gross GMV", fmt_inr(gross_gmv), f"Refund rate: {refund_rate:.2f}%")
    with c3:
        kpi_card("Net GMV", fmt_inr(net_gmv), "GMV minus linked refunds")
    with c4:
        kpi_card("Avg Order Value", f"₹{aov:,.2f}", "Gross GMV / order")

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        kpi_card("Contribution Margin", fmt_inr(total_cm), "Incl. store-night fixed costs")
    with c6:
        kpi_card("CM per Order", f"₹{cm_per_order:,.2f}", "Profitable" if cm_per_order > 0 else "Loss-making")
    with c7:
        kpi_card("Customer Repeat Rate", f"{repeat_rate:.2f}%", f"{int((cust_counts >= 2).sum()):,} / {len(cust_counts):,} customers ≥2 orders")
    with c8:
        kpi_card("On-Time Delivery", f"{on_time_pct:.2f}%", "Delivered ≤ promised mins")

    st.markdown("---")

    tabs = st.tabs([
        "Overview & Trends",
        "Unit Economics & Cities",
        "Service & Refunds",
        "Experiment & Novelty",
        "Forecast & Drill-Downs",
        "Ask the Data (SQL)",
    ])

    # ================= TAB 1: OVERVIEW & TRENDS =================
    with tabs[0]:
        col1, col2 = st.columns(2)
        with col1:
            # 1. Orders by Day and Night (weekly stacked bar)
            wk_dn = fdf.groupby(["week_num", "day_night"], as_index=False).agg(orders=("order_id", "count"))
            fig1 = px.bar(
                wk_dn, x="week_num", y="orders", color="day_night",
                color_discrete_map={"Night": C_NIGHT, "Day": C_DAY},
                title="1. Weekly Delivered Orders: Day vs Night",
                labels={"week_num": "Dataset Week", "orders": "Delivered Orders", "day_night": "Band"},
                barmode="stack",
            )
            if wk_min <= 9 <= wk_max:
                fig1.add_vline(x=8.5, line_dash="dash", line_color=C_WARN, annotation_text="Night Launch (W9)")
            fig1.update_layout(height=360, legend_title_text="")
            st.plotly_chart(fig1, use_container_width=True)

        with col2:
            # 2. GMV trends over time (daily line)
            daily_gmv = fdf.groupby(["order_date_ist", "day_night"], as_index=False).agg(net_gmv=("net_gmv", "sum"))
            fig2 = px.line(
                daily_gmv, x="order_date_ist", y="net_gmv", color="day_night",
                color_discrete_map={"Night": C_NIGHT, "Day": C_DAY},
                title="2. Daily Net GMV Trend (IST)",
                labels={"order_date_ist": "Date (IST)", "net_gmv": "Net GMV (₹)", "day_night": "Band"},
            )
            fig2.update_layout(height=360, legend_title_text="")
            st.plotly_chart(fig2, use_container_width=True)

        col3, col4 = st.columns(2)
        with col3:
            # 5. Orders by Hour (0-23 IST)
            hr_df = fdf.groupby(["order_hour_ist", "day_night"], as_index=False).agg(orders=("order_id", "count"))
            fig5 = px.bar(
                hr_df, x="order_hour_ist", y="orders", color="day_night",
                color_discrete_map={"Night": C_NIGHT, "Day": C_DAY},
                title="5. Orders by Hour of Day (IST)",
                labels={"order_hour_ist": "Hour of Day (IST)", "orders": "Delivered Orders"},
            )
            fig5.update_xaxes(dtick=1)
            fig5.update_layout(height=350, legend_title_text="")
            st.plotly_chart(fig5, use_container_width=True)

        with col4:
            # 6. Repeat customer analysis (order frequency bucket)
            rep_base = fdf[fdf["is_night"] == 1] if ("00-04 Night" in sel_hb and (fdf["is_night"] == 1).any()) else fdf
            rep_label = "Night Orders per Night Customer" if ("00-04 Night" in sel_hb and (fdf["is_night"] == 1).any()) else "Orders per Customer"
            oc = rep_base.groupby("customer_id").size()
            buckets = pd.cut(oc, bins=[0, 1, 2, 3, 4, 1000], labels=["1", "2", "3", "4", "5+"])
            bdf = buckets.value_counts().sort_index().reset_index()
            bdf.columns = ["order_bucket", "customers"]
            bdf["share_pct"] = 100.0 * bdf["customers"] / bdf["customers"].sum()
            fig6 = px.bar(
                bdf, x="order_bucket", y="customers", text=bdf["share_pct"].map(lambda v: f"{v:.1f}%"),
                title=f"6. Repeat Customer Distribution ({rep_label})",
                labels={"order_bucket": "Orders Placed", "customers": "Unique Customers"},
                color_discrete_sequence=[C_NIGHT],
            )
            fig6.update_traces(textposition="outside")
            fig6.update_layout(height=350)
            st.plotly_chart(fig6, use_container_width=True)

    # ================= TAB 2: UNIT ECONOMICS & CITIES =================
    with tabs[1]:
        st.markdown(
            '<div class="section-note"><b>Cost Formula (from cost_sheet.json):</b> '
            'Net Revenue = 22% × (GMV − Discount) + Delivery Fee. '
            'Contribution Margin = Net Revenue − Rider Cost (by IST hour) − ₹7 Packaging − ₹2,300/store-night '
            '(across all night-enabled store-nights, including zero-order store-nights).</div>',
            unsafe_allow_html=True,
        )
        col1, col2 = st.columns(2)
        with col1:
            # 3. Night vs Day CM breakdown
            dn_ue = fdf.groupby("day_night", as_index=False).agg(
                orders=("order_id", "count"),
                avg_net_rev=("net_revenue", "mean"),
                avg_rider=("rider_cost_per_order", "mean"),
                avg_pkg=("packaging_cost", "mean"),
                avg_store=("night_store_cost_alloc", "mean"),
                cm_per_order=("contribution_margin", "mean"),
            )
            fig3 = go.Figure()
            for _, row in dn_ue.iterrows():
                col_c = C_NIGHT if row["day_night"] == "Night" else C_DAY
                fig3.add_trace(go.Bar(
                    name=f"{row['day_night']} (n={int(row['orders']):,})",
                    x=["Net Revenue", "Rider Cost", "Packaging", "Night Store Cost", "CM / Order"],
                    y=[row["avg_net_rev"], -row["avg_rider"], -row["avg_pkg"], -row["avg_store"], row["cm_per_order"]],
                    marker_color=col_c,
                    text=[f"₹{row['avg_net_rev']:.1f}", f"-₹{row['avg_rider']:.1f}", f"-₹{row['avg_pkg']:.1f}",
                          f"-₹{row['avg_store']:.1f}", f"₹{row['cm_per_order']:.2f}"],
                    textposition="outside",
                ))
            fig3.add_hline(y=0, line_color="#0F172A", line_width=1)
            fig3.update_layout(
                barmode="group", height=380,
                title="3. Night vs Day Unit Economics per Order (₹)",
                yaxis_title="₹ per Order",
            )
            st.plotly_chart(fig3, use_container_width=True)

        with col2:
            # 4. Contribution Margin by City
            city_ue = fdf.groupby(["city", "day_night"], as_index=False).agg(
                orders=("order_id", "count"),
                total_cm=("contribution_margin", "sum"),
                cm_per_order=("contribution_margin", "mean"),
            )
            fig4 = px.bar(
                city_ue, x="city", y="cm_per_order", color="day_night", barmode="group",
                color_discrete_map={"Night": C_NIGHT, "Day": C_DAY},
                text=city_ue["cm_per_order"].map(lambda v: f"₹{v:.1f}"),
                title="4. Contribution Margin per Order by City (₹)",
                labels={"city": "City", "cm_per_order": "CM per Order (₹)", "day_night": "Band"},
            )
            fig4.add_hline(y=0, line_color="#0F172A", line_width=1)
            fig4.update_traces(textposition="outside")
            fig4.update_layout(height=380, legend_title_text="")
            st.plotly_chart(fig4, use_container_width=True)

        # Hour band economics table + chart
        hb_ue = fdf.groupby("hour_band", as_index=False).agg(
            orders=("order_id", "count"),
            aov=("gmv", "mean"),
            avg_net_rev=("net_revenue", "mean"),
            avg_rider_cost=("rider_cost_per_order", "mean"),
            avg_night_store_cost=("night_store_cost_alloc", "mean"),
            total_cm=("contribution_margin", "sum"),
            cm_per_order=("contribution_margin", "mean"),
        )
        hb_ue["idx"] = hb_ue["hour_band"].map({h: i for i, h in enumerate(hb_order)})
        hb_ue = hb_ue.sort_values("idx").drop(columns=["idx"])
        st.subheader("Contribution Margin by Hour Band")
        st.dataframe(
            hb_ue.style.format({
                "orders": "{:,}", "aov": "₹{:,.2f}", "avg_net_rev": "₹{:,.2f}",
                "avg_rider_cost": "₹{:,.2f}", "avg_night_store_cost": "₹{:,.2f}",
                "total_cm": "₹{:,.2f}", "cm_per_order": "₹{:,.2f}",
            }),
            use_container_width=True, hide_index=True,
        )

    # ================= TAB 3: SERVICE & REFUNDS =================
    with tabs[2]:
        col1, col2 = st.columns(2)
        with col1:
            # 7. On-time delivery comparison
            ot_df = fdf.groupby(["city", "day_night"], as_index=False).agg(
                on_time_pct=("is_on_time", lambda s: 100.0 * s.mean()),
                avg_delivered=("delivered_minutes", "mean"),
                avg_promised=("promised_minutes", "mean"),
            )
            fig7 = px.bar(
                ot_df, x="city", y="on_time_pct", color="day_night", barmode="group",
                color_discrete_map={"Night": C_NIGHT, "Day": C_DAY},
                text=ot_df["on_time_pct"].map(lambda v: f"{v:.1f}%"),
                title="7. On-Time Delivery % by City (Night vs Day)",
                labels={"on_time_pct": "On-Time %", "city": "City"},
            )
            fig7.update_traces(textposition="outside")
            fig7.update_yaxes(range=[0, 105])
            fig7.update_layout(height=360, legend_title_text="")
            st.plotly_chart(fig7, use_container_width=True)

        with col2:
            # 8. Refund rate comparison
            rf_df = fdf.groupby(["city", "day_night"], as_index=False).agg(
                gross_gmv=("gmv", "sum"),
                refunded_gmv=("refund_amount", "sum"),
                refund_orders=("has_refund", "sum"),
            )
            rf_df["refund_rate_pct"] = 100.0 * rf_df["refunded_gmv"] / rf_df["gross_gmv"]
            fig8 = px.bar(
                rf_df, x="city", y="refund_rate_pct", color="day_night", barmode="group",
                color_discrete_map={"Night": C_NIGHT, "Day": C_DAY},
                text=rf_df["refund_rate_pct"].map(lambda v: f"{v:.2f}%"),
                title="8. Refund Rate % (Refunded GMV / Gross GMV)",
                labels={"refund_rate_pct": "Refund Rate %", "city": "City"},
            )
            fig8.update_traces(textposition="outside")
            fig8.update_layout(height=360, legend_title_text="")
            st.plotly_chart(fig8, use_container_width=True)

        st.info(
            "**Data Quality Safeguard:** All 10,005 refunds carry a timestamp exactly 360 minutes (6 hours) "
            "after their parent order. Linking refunds via base `order_id` (stripping `-R`) prevents 4,303 refunds "
            "from flipping between Night and Day and 33 from flipping across the launch date."
        )

    # ================= TAB 4: EXPERIMENT & NOVELTY =================
    with tabs[3]:
        st.markdown(
            '<div class="section-note"><b>Intention-to-Treat (ITT) Population:</b> '
            'All 42,000 assigned users (including zero-order users) are included in experiment metrics. '
            'Sidebar filters apply to the city subset below; overall test statistics show the full randomised experiment.</div>',
            unsafe_allow_html=True,
        )
        col1, col2 = st.columns(2)
        with col1:
            # 9. Free-delivery vs control experiment bar chart
            if len(exp_res) > 0:
                key_metrics = [
                    "Night orders per assigned user (ITT)",
                    "Day orders per assigned user (ITT)",
                    "Night conversion rate (ITT)",
                ]
                sub_er = exp_res[exp_res["metric"].isin(key_metrics)].copy()
                # Plot orders per user
                sub_ord = exp_res[exp_res["metric"].isin([
                    "Night orders per assigned user (ITT)",
                    "Day orders per assigned user (ITT)",
                ])].copy()
                melt_ord = sub_ord.melt(
                    id_vars=["metric", "pct_lift", "p_value"],
                    value_vars=["free_delivery", "control"],
                    var_name="group", value_name="orders_per_user",
                )
                fig9 = px.bar(
                    melt_ord, x="metric", y="orders_per_user", color="group", barmode="group",
                    color_discrete_map={"free_delivery": C_FREE, "control": C_CTRL},
                    text=melt_ord["orders_per_user"].map(lambda v: f"{v:.4f}"),
                    title="9. Free-Delivery vs Control: Orders per Assigned User (ITT)",
                    labels={"metric": "", "orders_per_user": "Orders / Assigned User", "group": "Group"},
                )
                fig9.update_traces(textposition="outside")
                fig9.update_layout(height=370)
                st.plotly_chart(fig9, use_container_width=True)

        with col2:
            # 10. Weekly novelty-effect analysis
            if len(weekly_nov) > 0:
                fig10 = go.Figure()
                fig10.add_trace(go.Scatter(
                    x=weekly_nov["launch_week"], y=weekly_nov["pct_lift"],
                    mode="lines+markers+text",
                    name="% Lift (Free Delivery vs Control)",
                    line=dict(color=C_FREE, width=3),
                    marker=dict(size=9),
                    text=weekly_nov["pct_lift"].map(lambda v: f"{v:+.1f}%"),
                    textposition="top center",
                    error_y=dict(
                        type="data",
                        symmetric=False,
                        array=(weekly_nov["ci_95_high_lift"] - weekly_nov["pct_lift"]).tolist(),
                        arrayminus=(weekly_nov["pct_lift"] - weekly_nov["ci_95_low_lift"]).tolist(),
                        color="rgba(124, 58, 237, 0.35)",
                    ),
                ))
                fig10.add_hline(y=0, line_dash="dash", line_color=C_CTRL)
                fig10.update_layout(
                    title="10. Weekly Novelty Effect: Night Orders % Lift (95% CI)",
                    xaxis_title="Launch Week (1 = Sep 28, 8 = Nov 16)",
                    yaxis_title="% Lift vs Control",
                    xaxis=dict(dtick=1),
                    height=370,
                )
                st.plotly_chart(fig10, use_container_width=True)

        if len(exp_res) > 0:
            st.subheader("Complete Hypothesis Test Results (Welch's t-test / Two-Proportion z-test)")
            disp_er = exp_res.copy()
            disp_er["p_value"] = disp_er["p_value"].map(lambda p: "<0.0001" if p < 0.0001 else f"{p:.4f}")
            st.dataframe(disp_er, use_container_width=True, hide_index=True)

        if "experiment" in summary:
            inc = summary["experiment"]["incremental_economics"]
            nov = summary["experiment"]["novelty_trend"]
            st.markdown(
                f"**Key Takeaways:** Free delivery drove **+{inc['incremental_night_orders']:,.0f}** incremental night orders, "
                f"changing variable CM by **{fmt_inr(inc['incremental_night_var_cm'], 2)}** "
                f"(**₹{inc['incremental_var_cm_per_incremental_order']:,.2f}** per incremental order). "
                f"Novelty trend slope: **{nov['slope_pct_pt_per_week']:+.2f} pp/week** (p = {nov['p_value']:.4f})."
            )

    # ================= TAB 5: FORECAST & DRILL-DOWNS =================
    with tabs[4]:
        st.subheader("Four-Week Night Demand Forecast (SARIMAX, Weeks 17–20)")
        if len(forecast) > 0:
            hist = forecast[forecast["type"] == "actual"]
            fc = forecast[forecast["type"] == "forecast"]
            fig_fc = go.Figure()
            fig_fc.add_trace(go.Scatter(
                x=hist["date"], y=hist["night_orders"], mode="lines",
                name="Historical Actuals", line=dict(color=C_NIGHT, width=2),
            ))
            fig_fc.add_trace(go.Scatter(
                x=fc["date"], y=fc["upper_95"], mode="lines", line=dict(width=0),
                showlegend=False, hoverinfo="skip",
            ))
            fig_fc.add_trace(go.Scatter(
                x=fc["date"], y=fc["lower_95"], mode="lines", line=dict(width=0),
                fill="tonexty", fillcolor="rgba(124, 58, 237, 0.15)", name="95% CI",
            ))
            fig_fc.add_trace(go.Scatter(
                x=fc["date"], y=fc["upper_80"], mode="lines", line=dict(width=0),
                showlegend=False, hoverinfo="skip",
            ))
            fig_fc.add_trace(go.Scatter(
                x=fc["date"], y=fc["lower_80"], mode="lines", line=dict(width=0),
                fill="tonexty", fillcolor="rgba(124, 58, 237, 0.28)", name="80% CI",
            ))
            fig_fc.add_trace(go.Scatter(
                x=fc["date"], y=fc["night_orders"], mode="lines+markers",
                name="Forecast", line=dict(color=C_FREE, width=2.5, dash="dash"),
            ))
            fig_fc.update_layout(
                title="Daily Night Orders: Historical (W9–W16) & 4-Week Forecast (W17–W20)",
                xaxis_title="Date (IST)", yaxis_title="Night Orders / Day", height=360,
            )
            st.plotly_chart(fig_fc, use_container_width=True)

        st.subheader("Drill-Down Tables")
        dd_choice = st.selectbox(
            "Select drill-down view",
            ["12 Business Questions Answer Table", "Cities & Night/Day Economics", "Experiment Groups", "Customers (Top 200)", "Orders Sample (500 rows)"],
        )
        if dd_choice == "12 Business Questions Answer Table" and len(answers) > 0:
            st.dataframe(answers, use_container_width=True, hide_index=True)
        elif dd_choice == "Cities & Night/Day Economics":
            city_dd = fdf.groupby(["city", "day_night"], as_index=False).agg(
                orders=("order_id", "count"),
                gross_gmv=("gmv", "sum"),
                refunded_gmv=("refund_amount", "sum"),
                net_gmv=("net_gmv", "sum"),
                aov=("gmv", "mean"),
                net_revenue=("net_revenue", "sum"),
                rider_cost=("rider_cost_per_order", "sum"),
                packaging_cost=("packaging_cost", "sum"),
                night_store_cost=("night_store_cost_alloc", "sum"),
                contribution_margin=("contribution_margin", "sum"),
                cm_per_order=("contribution_margin", "mean"),
                on_time_pct=("is_on_time", lambda s: 100.0 * s.mean()),
            )
            st.dataframe(city_dd, use_container_width=True, hide_index=True)
        elif dd_choice == "Experiment Groups":
            exp_dd = fdf.groupby(["experiment_group", "day_night"], as_index=False).agg(
                orders=("order_id", "count"),
                unique_customers=("customer_id", "nunique"),
                gross_gmv=("gmv", "sum"),
                avg_delivery_fee=("delivery_fee", "mean"),
                avg_discount=("discount", "mean"),
                cm_per_order=("contribution_margin", "mean"),
                on_time_pct=("is_on_time", lambda s: 100.0 * s.mean()),
            )
            st.dataframe(exp_dd, use_container_width=True, hide_index=True)
        elif dd_choice == "Customers (Top 200)":
            cust_dd = (
                fdf.groupby(["customer_id", "city", "experiment_group"], as_index=False)
                .agg(
                    orders=("order_id", "count"),
                    night_orders=("is_night", "sum"),
                    total_gmv=("gmv", "sum"),
                    total_cm=("contribution_margin", "sum"),
                )
                .sort_values("total_gmv", ascending=False)
                .head(200)
            )
            st.dataframe(cust_dd, use_container_width=True, hide_index=True)
        else:
            st.dataframe(
                fdf[["order_id", "customer_id", "store_id", "city", "order_ts_ist", "day_night",
                     "experiment_group", "gmv", "discount", "delivery_fee", "refund_amount",
                     "is_on_time", "contribution_margin"]].head(500),
                use_container_width=True, hide_index=True,
            )

    # ================= TAB 6: ASK THE DATA (READ-ONLY SQL ASSISTANT) =================
    with tabs[5]:
        st.subheader("Ask the Data — Read-Only SQL Assistant")
        engine_label = (
            "SQLite (`data/zippto.db`, strictly `?mode=ro`)"
            if DB_PATH.exists()
            else "DuckDB (in-memory read-only over cleaned Parquet/CSV)"
        )
        st.caption(f"Active query engine: {engine_label}.")

        presets = [
            "Net GMV by city ranked",
            "Night vs day contribution margin",
            "Which city has the worst night margin?",
            "Experiment free delivery vs control lift",
            "Weekly novelty effect by launch week",
            "On-time delivery % by city and band",
            "Refund rate by night and day",
            "Night repeat rate",
            "How many duplicates were removed?",
            "How many raw rows are in UTC?",
            "Night store performance",
        ]
        preset = st.selectbox("Quick questions", ["(Type your own below)"] + presets)
        nl_q = st.text_input(
            "Ask a business question in plain English:",
            value="" if preset == "(Type your own below)" else preset,
            placeholder="e.g., What is the contribution margin by city?",
        )

        if nl_q:
            desc, gen_sql = nl_to_sql(nl_q)
            st.markdown(f"**Interpreted intent:** {desc}")
            sql_box = st.text_area("Generated Read-Only SQL (editable):", value=gen_sql, height=130)
            if st.button("Run Read-Only Query", type="primary"):
                ok, result = is_safe_readonly_sql(sql_box)
                if not ok:
                    st.error(f"Blocked: {result}")
                else:
                    try:
                        res_df = run_readonly_sql(result)
                        st.success(f"Returned {len(res_df):,} rows.")
                        st.dataframe(res_df, use_container_width=True, hide_index=True)
                    except Exception as exc:
                        st.error(f"SQL Error: {exc}")


if __name__ == "__main__":
    main()
