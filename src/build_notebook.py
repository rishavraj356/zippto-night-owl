"""Creates notebooks/zippto_analysis.ipynb programmatically using nbformat."""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "notebooks" / "zippto_analysis.ipynb"

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.14"},
}

cells = []
md = nbf.v4.new_markdown_cell
code = nbf.v4.new_code_cell

cells.append(md("""# Zippto – Night Owl Experiment: End-to-End Business Analytics

**Objective:** Determine whether midnight-to-4 AM (IST) grocery delivery is commercially viable and whether free delivery builds sustainable customer habits.

**Definitions:**
- **Night:** 00:00–03:59:59 IST (converted from mixed UTC/IST timestamps first)
- **Day:** All other hours
- **Since launch:** 28 September 2026, 00:00 IST onwards (Weeks 9–16)
- **Net Revenue:** `22% × (GMV − discount) + delivery_fee` (per `cost_sheet.json`)
- **Contribution Margin:** `Net Revenue − Rider Cost (by IST hour) − ₹7 Packaging − ₹2,300/store-night` (full 896 store-night spine)"""))

cells.append(code("""import json, sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
import statsmodels.formula.api as smf

ROOT = Path("..").resolve()
CLEAN_DIR = ROOT / "data" / "cleaned"
OUT_DIR = ROOT / "outputs"
DB_PATH = ROOT / "data" / "zippto.db"

orders = pd.read_csv(CLEAN_DIR / "orders_delivered_cleaned.csv")
store_nights = pd.read_csv(CLEAN_DIR / "store_nights.csv")
exp_df = pd.read_csv(CLEAN_DIR / "experiment_assignment_cleaned.csv")
customers = pd.read_csv(CLEAN_DIR / "customers_cleaned.csv")
summary = json.loads((OUT_DIR / "analysis_summary.json").read_text())

print(f"Cleaned delivered orders loaded: {len(orders):,}")
print(f"Store-night spine rows: {len(store_nights)} (zero-order: {(store_nights['night_orders_in_store_night']==0).sum()})")
print(f"Assigned experiment users: {len(exp_df):,}")"""))

cells.append(md("## 1. Data Quality Audit & SQL vs Python Reconciliation"))
cells.append(code("""dq = summary["data_quality"]
ver = summary["business_questions"]["verification"]
audit_tbl = pd.DataFrame([
    ("Raw order rows", dq["raw_orders_rows"]),
    ("Raw UTC rows (legacy_pos)", dq["raw_utc_rows"]),
    ("UTC rows reclassified (day↔night)", dq["utc_total_reclassified"]),
    ("City spelling variants normalized (rows)", dq["city_spelling_rows_changed"]),
    ("Naive exact full-row duplicates", dq["naive_exact_full_row_dups"]),
    ("True duplicate order_id rows removed", dq["dup_removed_total"]),
    ("Unique test orders removed", dq["test_removed_after_dedup"]),
    ("Unique refund rows linked (via base order_id)", dq["refund_rows_separated"]),
    ("Refunds saved from 6-hr night/day flip", dq["refunds_night_day_flipped_if_unlinked"]),
    ("Unique cancelled orders excluded from delivered", dq["cancelled_removed_for_delivered_table"]),
    ("Final cleaned delivered orders (16 wks)", dq["delivered_orders_final"]),
], columns=["Metric", "Count"])
display(audit_tbl)
print("SQL vs Python exact reconciliation diffs:", ver)"""))

cells.append(md("## 2. Complete Answer Table — All 12 Business Questions (Verified via SQLite)"))
cells.append(code("""answers = pd.read_csv(OUT_DIR / "answer_table.csv")
pd.set_option("display.max_colwidth", 120)
display(answers[["q_num", "question", "answer", "methodology"]])"""))

cells.append(md("## 3. Unit Economics: Night vs Day, City & Store-Night Density"))
cells.append(code("""city_econ = pd.read_csv(OUT_DIR / "city_economics.csv")
display(city_econ[city_econ["day_night"]=="Night"][[
    "city", "orders", "actual_orders_per_store_night", "aov",
    "avg_net_revenue", "avg_rider_cost", "avg_packaging_cost",
    "avg_night_store_cost", "cm_before_fixed_store_per_order",
    "breakeven_orders_per_store_night", "cm_per_order", "contribution_margin"
]].sort_values("cm_per_order"))"""))

cells.append(code("""hb_econ = pd.read_csv(OUT_DIR / "hour_band_economics.csv")
fig_hb = px.bar(
    hb_econ, x="hour_band", y="cm_per_order",
    color=hb_econ["cm_per_order"] > 0,
    color_discrete_map={True: "#10B981", False: "#EF4444"},
    text=hb_econ["cm_per_order"].map(lambda v: f"₹{v:.1f}"),
    title="Contribution Margin per Order by Hour Band (Since Launch)",
    labels={"hour_band": "Hour Band (IST)", "cm_per_order": "CM / Order (₹)"},
)
fig_hb.update_traces(textposition="outside")
fig_hb.update_layout(showlegend=False, height=400)
fig_hb.show()"""))

cells.append(code("""post = orders[orders["is_post_launch"] == 1]
city_n = city_econ[city_econ["day_night"]=="Night"].sort_values("cm_per_order")
fig_city = px.bar(
    city_n, x="city", y="cm_per_order",
    color="actual_orders_per_store_night",
    text=city_n["cm_per_order"].map(lambda v: f"₹{v:.2f}"),
    title="Night Contribution Margin per Order by City (colored by Orders/Store-Night)",
    labels={"city": "City", "cm_per_order": "Night CM / Order (₹)", "actual_orders_per_store_night": "Ord/SN"},
)
fig_city.add_hline(y=0, line_color="black")
fig_city.update_traces(textposition="outside")
fig_city.show()"""))

cells.append(md("### Refund Sensitivity & Steady-State ₹25 Fee Simulation"))
cells.append(code("""display(pd.DataFrame(summary["unit_economics"]["refund_sensitivity"]))

print("\\n--- Night Economics by Experiment Group ---")
display(pd.DataFrame(summary["unit_economics"]["night_by_experiment_group"]))"""))

cells.append(md("## 4. Free-Delivery Experiment & Novelty Effect Analysis (ITT, n = 42,000)"))
cells.append(code("""exp_s = summary["experiment"]
print(f"Free Delivery n = {exp_s['n_free_delivery']:,} | Control n = {exp_s['n_control']:,} | SRM p = {exp_s['srm_p_value']:.4f} | City balance p = {exp_s['city_balance_p_value']:.4f}")
display(pd.DataFrame(exp_s["balance_checks"]))

exp_res = pd.read_csv(OUT_DIR / "experiment_results.csv")
display(exp_res)"""))

cells.append(code("""weekly_nov = pd.read_csv(OUT_DIR / "weekly_novelty.csv")
display(weekly_nov[["launch_week", "free_del_orders", "control_orders", "free_del_per_user", "control_per_user", "pct_lift", "ci_95_low_lift", "ci_95_high_lift", "p_value"]])

fig_nov = go.Figure()
fig_nov.add_trace(go.Scatter(
    x=weekly_nov["launch_week"], y=weekly_nov["pct_lift"],
    mode="lines+markers+text", name="% Lift vs Control",
    line=dict(color="#7C3AED", width=3),
    text=weekly_nov["pct_lift"].map(lambda v: f"{v:+.1f}%"),
    textposition="top center",
    error_y=dict(
        type="data", symmetric=False,
        array=(weekly_nov["ci_95_high_lift"] - weekly_nov["pct_lift"]).tolist(),
        arrayminus=(weekly_nov["pct_lift"] - weekly_nov["ci_95_low_lift"]).tolist(),
    ),
))
fig_nov.add_hline(y=0, line_dash="dash", line_color="#64748B")
fig_nov.update_layout(
    title="Weekly Novelty Decay: Free-Delivery Night Order Lift (LW1–LW8)",
    xaxis_title="Launch Week (1 = Sep 28, 8 = Nov 16)",
    yaxis_title="% Lift vs Control",
    height=400,
)
fig_nov.show()
print("Novelty trend:", exp_s["novelty_trend"])
print("Incremental economics:", exp_s["incremental_economics"])"""))

cells.append(md("## 5. Bonus Analyses: Day-Order Spillover & 4-Week SARIMAX Forecast"))
cells.append(code("""ba = summary["bonus"]["bonus_a_day_spillover"]
print("Bonus A — Night users vs Non-night users (day orders):")
print(f"  Raw post-launch day orders: {ba['night_users_avg_post_day_orders']:.4f} vs {ba['non_night_users_avg_post_day_orders']:.4f} (p={ba['raw_p_value']:.4f})")
print(f"  Controlled OLS effect (HC3): {ba['ols_controlled_effect_is_night_user']:+.4f} (95% CI [{ba['ols_ci_low']:.4f}, {ba['ols_ci_high']:.4f}], p={ba['ols_controlled_p_value']:.4f})")
display(pd.DataFrame(ba["buckets"]))

bb = summary["bonus"]["bonus_b_demand_forecast"]
print(f"\\nBonus B — {bb['model']} | 14d Holdout MAPE = {bb['holdout_validation_14d']['mape_pct']:.2f}%")
print(f"  4-week forecast (W17-W20): {bb['total_forecast_4wk_orders']:,.0f} orders (95% PI: {bb['total_forecast_4wk_ci95']})")
fc_all = pd.read_csv(OUT_DIR / "demand_forecast.csv")
hist = fc_all[fc_all["type"]=="actual"]
fc = fc_all[fc_all["type"]=="forecast"]
fig_fc = go.Figure()
fig_fc.add_trace(go.Scatter(x=hist["date"], y=hist["night_orders"], name="Actuals", line=dict(color="#4F46E5")))
fig_fc.add_trace(go.Scatter(x=fc["date"], y=fc["upper_95"], line=dict(width=0), showlegend=False))
fig_fc.add_trace(go.Scatter(x=fc["date"], y=fc["lower_95"], fill="tonexty", fillcolor="rgba(124,58,237,0.18)", line=dict(width=0), name="95% PI"))
fig_fc.add_trace(go.Scatter(x=fc["date"], y=fc["night_orders"], name="Forecast", line=dict(color="#7C3AED", dash="dash")))
fig_fc.update_layout(title="4-Week Night Order Forecast (Weeks 17–20)", xaxis_title="Date (IST)", yaxis_title="Orders/Day", height=400)
fig_fc.show()"""))

nb.cells = cells
nbf.write(nb, NB_PATH)
print("Wrote notebook:", NB_PATH)
