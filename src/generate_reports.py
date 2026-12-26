"""
Generates high-resolution charts and all three required PDF deliverables:
  1. reports/cfo_memo.pdf               (strictly 1 page, executive CFO memo)
  2. reports/data_quality_report.pdf    (complete data quality & audit report)
  3. reports/final_business_report.pdf  (comprehensive business analytics report)
"""

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_zippto")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, cm
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT, TA_JUSTIFY
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, HRFlowable, KeepTogether
)

# Register DejaVu Sans family for crisp Unicode (₹, →, −, ×, ≤, etc.)
_FONT_DIR = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DVSans", str(_FONT_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DVSans-Bold", str(_FONT_DIR / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DVSans-Italic", str(_FONT_DIR / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DVSans-BoldItalic", str(_FONT_DIR / "DejaVuSans-BoldOblique.ttf")))
addMapping("DVSans", 0, 0, "DVSans")
addMapping("DVSans", 1, 0, "DVSans-Bold")
addMapping("DVSans", 0, 1, "DVSans-Italic")
addMapping("DVSans", 1, 1, "DVSans-BoldItalic")

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"
CHART_DIR = OUT_DIR / "charts"
REP_DIR = ROOT / "reports"
CHART_DIR.mkdir(parents=True, exist_ok=True)
REP_DIR.mkdir(parents=True, exist_ok=True)

# Brand palette
INDIGO = "#4F46E5"
SKY = "#0EA5E9"
VIOLET = "#7C3AED"
EMERALD = "#10B981"
ROSE = "#EF4444"
AMBER = "#F59E0B"
SLATE = "#475569"
DARK = "#0F172A"
LIGHT_BG = "#F1F5F9"
SOFT_INDIGO = "#EEF2FF"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
})


def load_inputs():
    summary = json.loads((OUT_DIR / "analysis_summary.json").read_text())
    answers = pd.read_csv(OUT_DIR / "answer_table.csv")
    city_econ = pd.read_csv(OUT_DIR / "city_economics.csv")
    hb_econ = pd.read_csv(OUT_DIR / "hour_band_economics.csv")
    exp_res = pd.read_csv(OUT_DIR / "experiment_results.csv")
    weekly_nov = pd.read_csv(OUT_DIR / "weekly_novelty.csv")
    forecast = pd.read_csv(OUT_DIR / "demand_forecast.csv")
    store_perf = pd.read_csv(OUT_DIR / "store_night_economics.csv")
    orders = pd.read_csv(ROOT / "data" / "cleaned" / "orders_delivered_cleaned.csv")
    return summary, answers, city_econ, hb_econ, exp_res, weekly_nov, forecast, store_perf, orders


def make_charts(summary, city_econ, hb_econ, weekly_nov, forecast, store_perf, orders):
    paths = {}

    # 1. City Night CM per order + Breakeven volume
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6), dpi=200)
    cn = city_econ[city_econ["day_night"] == "Night"].sort_values("cm_per_order")
    bar_colors = [ROSE if v < -20 else AMBER if v < 0 else EMERALD for v in cn["cm_per_order"]]
    bars = ax1.barh(cn["city"], cn["cm_per_order"], color=bar_colors, height=0.58)
    ax1.axvline(0, color=DARK, lw=1)
    ax1.set_title("Night CM per Order by City (INR)")
    ax1.set_xlabel("Contribution Margin / Order (INR)")
    ax1.set_xlim(-68, 12)
    ax1.grid(axis="x", alpha=0.7)
    for b, val in zip(bars, cn["cm_per_order"]):
        ax1.text(val - 1.5, b.get_y() + b.get_height()/2, f"Rs {val:.2f}", va="center", ha="right", fontsize=8, fontweight="bold", color=DARK)

    # Steady-state orders/store-night vs breakeven (Control Rs 25 fee = 37.1)
    cn_s = cn.sort_values("actual_orders_per_store_night")
    y_pos = np.arange(len(cn_s))
    ax2.barh(y_pos, cn_s["actual_orders_per_store_night"], color=INDIGO, height=0.55, label="Actual (blended)")
    ax2.axvline(47.2, color=ROSE, ls="--", lw=1.4, label="Breakeven blended (47.2)")
    ax2.axvline(37.1, color=EMERALD, ls="-.", lw=1.4, label="Breakeven @ Rs 25 fee (37.1)")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(cn_s["city"])
    ax2.set_title("Orders per Store-Night vs Breakeven")
    ax2.set_xlabel("Night Orders / Store-Night")
    ax2.set_xlim(0, 56)
    ax2.legend(fontsize=7, loc="lower right", frameon=True)
    ax2.grid(axis="x", alpha=0.7)
    for y, val in zip(y_pos, cn_s["actual_orders_per_store_night"]):
        ax2.text(val + 0.7, y, f"{val:.1f}", va="center", fontsize=8, fontweight="bold")

    plt.tight_layout()
    p = CHART_DIR / "city_night_economics.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    paths["city_night"] = str(p)

    # 2. Night vs Day Unit Economics waterfall comparison
    fig, ax = plt.subplots(figsize=(8.6, 3.5), dpi=200)
    labels = ["Net Revenue", "Rider Cost", "Packaging", "Night Store\nCost (Fixed)", "Contribution\nMargin"]
    x = np.arange(len(labels))
    w = 0.36
    night_vals = [113.71, -58.00, -7.00, -70.23, -21.52]
    day_vals = [138.99, -34.81, -7.00, 0.00, 97.17]
    b1 = ax.bar(x - w/2, day_vals, w, color=SKY, label="Day (n=144,383)")
    b2 = ax.bar(x + w/2, night_vals, w, color=INDIGO, label="Night (n=29,343)")
    ax.axhline(0, color=DARK, lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("INR per Order")
    ax.set_title("Unit Economics per Delivered Order: Day vs Night (Since Launch)")
    ax.legend(fontsize=8.5, frameon=True)
    ax.grid(axis="y", alpha=0.7)
    ax.set_ylim(-95, 165)
    for bars in (b1, b2):
        for bar in bars:
            v = bar.get_height()
            offset = 4 if v >= 0 else -11
            ax.text(bar.get_x() + bar.get_width()/2, v + offset, f"{v:+.1f}" if v != 0 else "0.0",
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=DARK)
    plt.tight_layout()
    p = CHART_DIR / "unit_economics_comparison.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    paths["ue_comp"] = str(p)

    # 3. Novelty Decay Chart (Launch Weeks 1-8)
    fig, ax = plt.subplots(figsize=(8.6, 3.4), dpi=200)
    lw = weekly_nov["launch_week"].values
    lift = weekly_nov["pct_lift"].values
    yerr_lo = lift - weekly_nov["ci_95_low_lift"].values
    yerr_hi = weekly_nov["ci_95_high_lift"].values - lift
    ax.errorbar(lw, lift, yerr=[yerr_lo, yerr_hi], fmt="o-", color=VIOLET, lw=2.3, ms=7, capsize=4, label="Weekly % lift (95% CI)")
    # Trend line
    nt = summary["experiment"]["novelty_trend"]
    ax.plot(lw, nt["intercept"] + nt["slope_pct_pt_per_week"] * lw, ls="--", color=ROSE, lw=1.5,
            label=f"Linear decay: {nt['slope_pct_pt_per_week']:.2f} pp/wk (p={nt['p_value']:.4f})")
    ax.axhline(0, color=SLATE, ls=":", lw=1.2)
    for x_i, y_i, hi_i in zip(lw, lift, weekly_nov["ci_95_high_lift"].values):
        ax.text(x_i, hi_i + 1.8, f"{y_i:+.1f}%", ha="center", fontsize=8, fontweight="bold", color=DARK)
    ax.set_xticks(lw)
    ax.set_xticklabels([f"LW{i}" for i in lw])
    ax.set_ylabel("% Lift vs Control (Night Orders/User)")
    ax.set_xlabel("Launch Week (LW1 = 28 Sep 2026, LW8 = 16 Nov 2026)")
    ax.set_title("Free-Delivery Novelty Decay: Lift Collapses from +36.6% (LW1) to 0.0% (LW8)")
    ax.set_ylim(-14, 56)
    ax.grid(axis="y", alpha=0.7)
    ax.legend(fontsize=8, loc="upper right", frameon=True)
    plt.tight_layout()
    p = CHART_DIR / "novelty_decay.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    paths["novelty"] = str(p)

    # 4. Orders by Hour & Weekly Volume
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.4), dpi=200)
    post = orders[orders["is_post_launch"] == 1]
    hr = post.groupby(["order_hour_ist", "day_night"]).size().unstack(fill_value=0)
    for col, c in [("Day", SKY), ("Night", INDIGO)]:
        if col in hr.columns:
            ax1.bar(hr.index, hr[col], color=c, label=col, width=0.82)
    ax1.set_title("Orders by Hour of Day (IST, Since Launch)")
    ax1.set_xlabel("Hour (IST)")
    ax1.set_ylabel("Delivered Orders")
    ax1.set_xticks(range(0, 24, 2))
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.7)

    wk = orders.groupby(["week_num", "day_night"]).size().unstack(fill_value=0)
    ax2.bar(wk.index, wk.get("Day", 0), color=SKY, label="Day", width=0.72)
    ax2.bar(wk.index, wk.get("Night", 0), bottom=wk.get("Day", 0), color=INDIGO, label="Night", width=0.72)
    ax2.axvline(8.5, color=AMBER, ls="--", lw=1.5, label="Launch (W9)")
    ax2.set_title("Weekly Orders Across All 16 Weeks")
    ax2.set_xlabel("Dataset Week (W1 = Aug 3)")
    ax2.set_ylabel("Delivered Orders")
    ax2.set_xticks(range(1, 17, 2))
    ax2.legend(fontsize=7.5)
    ax2.grid(axis="y", alpha=0.7)
    plt.tight_layout()
    p = CHART_DIR / "volume_profiles.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    paths["volume"] = str(p)

    # 5. Four-week night demand forecast
    fig, ax = plt.subplots(figsize=(8.8, 3.3), dpi=200)
    hist = forecast[forecast["type"] == "actual"].copy()
    fc = forecast[forecast["type"] == "forecast"].copy()
    hist_d = pd.to_datetime(hist["date"])
    fc_d = pd.to_datetime(fc["date"])
    ax.plot(hist_d, hist["night_orders"], color=INDIGO, lw=1.8, label="Actual Night Orders (W9-W16)")
    ax.plot(fc_d, fc["night_orders"], color=VIOLET, lw=2.0, ls="--", label="Forecast (W17-W20)")
    ax.fill_between(fc_d, fc["lower_95"], fc["upper_95"], color=VIOLET, alpha=0.14, label="95% Prediction Interval")
    ax.fill_between(fc_d, fc["lower_80"], fc["upper_80"], color=VIOLET, alpha=0.25, label="80% Prediction Interval")
    ax.axvline(fc_d.iloc[0], color=SLATE, ls=":", lw=1.2)
    ax.set_title("4-Week Daily Night Order Forecast: SARIMAX(1,0,0)(1,0,0,7) | 14d Holdout MAPE = 3.73%")
    ax.set_ylabel("Night Orders / Day")
    ax.set_xlabel("Date (IST)")
    ax.legend(fontsize=7.5, loc="lower left", ncol=2, frameon=True)
    ax.grid(axis="y", alpha=0.7)
    fig.autofmt_xdate()
    plt.tight_layout()
    p = CHART_DIR / "demand_forecast.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    paths["forecast"] = str(p)

    # 6. Service Quality (On-Time & Refund Rate)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.2), dpi=200)
    dn_ot = [66.58, 80.31]
    dn_rf = [1.81, 2.72]
    b1 = ax1.bar(["Day\n(10 min SLA)", "Night\n(15 min SLA)"], dn_ot, color=[SKY, INDIGO], width=0.5)
    ax1.set_ylim(0, 100)
    ax1.set_title("On-Time Delivery % (Since Launch)")
    ax1.set_ylabel("On-Time %")
    ax1.grid(axis="y", alpha=0.7)
    for b, v in zip(b1, dn_ot):
        ax1.text(b.get_x() + b.get_width()/2, v + 2, f"{v:.2f}%", ha="center", fontweight="bold", fontsize=9)

    b2 = ax2.bar(["Day Orders", "Night Orders"], dn_rf, color=[SKY, ROSE], width=0.5)
    ax2.set_ylim(0, 3.5)
    ax2.set_title("Refund Rate % (Refunded GMV / GMV)")
    ax2.set_ylabel("Refund Rate %")
    ax2.grid(axis="y", alpha=0.7)
    for b, v in zip(b2, dn_rf):
        ax2.text(b.get_x() + b.get_width()/2, v + 0.08, f"{v:.2f}%", ha="center", fontweight="bold", fontsize=9)
    plt.tight_layout()
    p = CHART_DIR / "service_refunds.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    paths["service"] = str(p)

    # 7. Data Cleaning Funnel
    fig, ax = plt.subplots(figsize=(8.6, 2.9), dpi=200)
    stages = ["Raw Rows", "After Dedup\n(-3,702)", "After Test Removal\n(-900)", "Excl. Cancelled\n(-8,661)", "Delivered Orders\n(excl. 10,005 refunds)"]
    counts = [340249, 336547, 335647, 326986, 316981]
    colors_f = ["#64748B", "#475569", INDIGO, VIOLET, EMERALD]
    bars = ax.bar(stages, counts, color=colors_f, width=0.58)
    ax.set_ylim(290000, 352000)
    ax.set_title("Order Cleaning Waterfall: Raw CSV (340,249) to Final Delivered Orders (316,981)")
    ax.set_ylabel("Row Count")
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="y", alpha=0.7)
    for b, v in zip(bars, counts):
        ax.text(b.get_x() + b.get_width()/2, v + 1200, f"{v:,}", ha="center", fontsize=8.5, fontweight="bold")
    plt.tight_layout()
    p = CHART_DIR / "cleaning_funnel.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    paths["funnel"] = str(p)

    return paths


def base_styles():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("TitleBig", parent=styles["Title"], fontName="DVSans-Bold", fontSize=16.5, textColor=colors.HexColor(DARK), spaceAfter=4, alignment=TA_LEFT))
    styles.add(ParagraphStyle("Subtitle", parent=styles["Normal"], fontName="DVSans", fontSize=8.8, textColor=colors.HexColor(SLATE), spaceAfter=6))
    styles.add(ParagraphStyle("H2", parent=styles["Heading2"], fontName="DVSans-Bold", fontSize=10.5, textColor=colors.HexColor(INDIGO), spaceBefore=7, spaceAfter=3))
    styles.add(ParagraphStyle("Body", parent=styles["Normal"], fontName="DVSans", fontSize=8.0, leading=11.4, textColor=colors.HexColor(DARK), spaceAfter=4))
    styles.add(ParagraphStyle("BodySmall", parent=styles["Normal"], fontName="DVSans", fontSize=6.8, leading=9.2, textColor=colors.HexColor(DARK)))
    styles.add(ParagraphStyle("Callout", parent=styles["Normal"], fontName="DVSans-Bold", fontSize=8.1, leading=11.2, textColor=colors.HexColor("#1E1B4B")))
    styles.add(ParagraphStyle("KpiBig", parent=styles["Normal"], fontName="DVSans-Bold", fontSize=11.0, textColor=colors.HexColor(INDIGO), alignment=TA_CENTER, leading=13.5))
    styles.add(ParagraphStyle("KpiLbl", parent=styles["Normal"], fontName="DVSans", fontSize=6.4, textColor=colors.HexColor(SLATE), alignment=TA_CENTER))
    return styles


def styled_table(data, col_widths, font_size=7.2, header_bg=INDIGO):
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "DVSans-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), font_size),
        ("FONTNAME", (0, 1), (-1, -1), "DVSans"),
        ("FONTSIZE", (0, 1), (-1, -1), font_size),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
        ("TOPPADDING", (0, 0), (-1, -1), 3.0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.0),
    ]))
    return t


def build_cfo_memo(summary, charts, styles):
    """Strictly ONE crisp executive page!"""
    out = REP_DIR / "cfo_memo.pdf"
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=1.2*cm, rightMargin=1.2*cm, topMargin=0.8*cm, bottomMargin=0.7*cm)
    el = []

    # Header bar
    hdr = Table(
        [[Paragraph("<b>MEMORANDUM — ZIPPTO NIGHT OWL EXPERIMENT</b>", ParagraphStyle("mh", fontName="DVSans-Bold", fontSize=11.5, textColor=colors.white)),
          Paragraph("<b>DECISION MEMO</b><br/>26 Dec 2026", ParagraphStyle("mr", fontName="DVSans", fontSize=7.4, textColor=colors.HexColor("#E0E7FF"), alignment=TA_RIGHT))]],
        colWidths=[13.8*cm, 4.8*cm],
    )
    hdr.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(DARK)),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    el.append(hdr)
    el.append(Spacer(1, 3.5))

    meta = Table([[
        Paragraph("<b>TO:</b> Chief Financial Officer, Zippto", styles["BodySmall"]),
        Paragraph("<b>FROM:</b> Senior Data &amp; Product Analytics", styles["BodySmall"]),
        Paragraph("<b>DATA:</b> 316,981 cleaned delivered orders (16 wks)", styles["BodySmall"]),
    ]], colWidths=[5.5*cm, 5.9*cm, 7.2*cm])
    meta.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(LIGHT_BG)), ("TOPPADDING", (0,0), (-1,-1), 3), ("BOTTOMPADDING", (0,0), (-1,-1), 3), ("LEFTPADDING", (0,0), (-1,-1), 7)]))
    el.append(meta)
    el.append(Spacer(1, 4.5))

    # Executive Recommendation box
    rec_box = Table([[Paragraph(
        "<b>EXECUTIVE RECOMMENDATION: CONTINUE WITH TARGETED CHANGES (END FREE DELIVERY &amp; CONSOLIDATE LOW-DENSITY CITIES)</b><br/>"
        "<font size='7.0'>Do <b>not</b> shut down Night Owl globally, and do <b>not</b> continue free delivery. Immediately restore the ₹25 night delivery fee "
        "across all cities, retain all 4 stores in Bengaluru (profitable at ₹25 fee) and 3–4 optimized stores in Mumbai, and consolidate "
        "Gurugram &amp; Hyderabad from 4 dark stores to 2 hub stores each (or pause lowest-volume stores) to lift density above 37 orders/store-night.</font>",
        styles["Callout"],
    )]], colWidths=[18.6*cm])
    rec_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(SOFT_INDIGO)),
        ("LINEBEFORE", (0, 0), (0, -1), 4, colors.HexColor(INDIGO)),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    el.append(rec_box)
    el.append(Spacer(1, 4.5))

    # 4 Headline KPI strip
    kpis = Table([[
        Paragraph("<b>−₹21.52 / ord</b><br/><font size='6.0' color='#475569'>Night CM (−₹6.32 L total)</font>", styles["KpiBig"]),
        Paragraph("<b>+₹48.71 / ord</b><br/><font size='6.0' color='#475569'>Night Variable CM (pre-store)</font>", styles["KpiBig"]),
        Paragraph("<b>+36.6% → 0.0%</b><br/><font size='6.0' color='#475569'>Free-Del Lift (LW1 → LW8)</font>", styles["KpiBig"]),
        Paragraph("<b>−₹117.94 / ord</b><br/><font size='6.0' color='#475569'>Var CM / Incr. Free-Del Order</font>", styles["KpiBig"]),
    ]], colWidths=[4.65*cm]*4)
    kpis.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("BACKGROUND", (0, 0), (-1, -1), colors.white),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    el.append(kpis)
    el.append(Spacer(1, 3.5))

    # 3 Core Questions Distinction + 3 Evidence Points
    el.append(Paragraph("<b>1. Three Core Answers &amp; Strongest Numerical Evidence</b>", styles["H2"]))
    ev_data = [
        ["Strategic Question", "Verdict", "Strongest Evidence (Cleaned Post-Launch Data, 28 Sep – 22 Nov 2026)"],
        ["Is night delivery\nprofitable today?", "NO\n(Fixable)", "Blended night CM is <b>−₹21.52/order (−₹6.32 L)</b> vs Day +₹97.17/order (+₹1.40 Cr). "
         "However, variable CM is <b>+₹48.71/order</b> (₹61.99 at ₹25 fee). The loss stems from spreading ₹20.61 L fixed store cost "
         "(896 store-nights × ₹2,300) over low density in Hyderabad (22.6/night, −₹52.14/ord) &amp; Gurugram (23.4/night, −₹50.65/ord)."],
        ["Does it generate\nadditional demand?", "YES\n(Incremental)", "Night orders are <b>16.9% of post-launch volume</b> (29,343 orders, ₹1.39 Cr gross GMV, "
         "85.7% repeat rate). Controlled OLS shows night users do <b>not</b> reduce day ordering (−0.03 day orders, p=0.234), "
         "confirming night demand is additive rather than shifted from daytime."],
        ["Does free delivery build\nsustainable habits?", "NO\n(Novelty Only)", "Aggregate ITT lift is <b>+14.86%</b> (0.7467 vs 0.6501 night orders/user, p&lt;0.0001), "
         "but decays linearly at <b>−4.26 pp/week</b> (R²=0.81, p=0.0022): from <b>+36.6% in LW1</b> to <b>−0.03% in LW8 (p=0.994)</b>. "
         "Waiving ₹25 lost <b>₹2.55 L in variable CM</b> (−₹117.94 per incremental order)."],
    ]
    t_ev = styled_table(
        [[Paragraph(str(c), ParagraphStyle("tc", fontName="DVSans-Bold" if r==0 else "DVSans", fontSize=6.6, leading=8.6, textColor=colors.white if r==0 else colors.HexColor(DARK))) for c in row] for r, row in enumerate(ev_data)],
        [3.1*cm, 2.2*cm, 13.3*cm],
    )
    el.append(t_ev)
    el.append(Spacer(1, 4))

    # Mini embedded visual (sized to stay strictly on Page 1!)
    el.append(Image(charts["novelty"], width=16.8*cm, height=5.8*cm))
    el.append(Spacer(1, 3))

    # 2. Financial Implications Table (Steady-State ₹25 Fee) — wrapped Paragraphs!
    el.append(Paragraph("<b>2. Financial Implications: Restoring the ₹25 Delivery Fee (Control-Rate Run Rate)</b>", styles["H2"]))
    fin_raw = [
        ["City (4 stores)", "Actual Night\nOrd/SN", "Actual Night CM\n(Blended)", "Steady-State\nOrd/SN (₹25)", "BE\nOrd/SN", "Est. 8-Wk CM\n(@ ₹25 Fee)", "Recommended Action"],
        ["Bengaluru", "45.0", "−₹17,816 (−₹1.77)", "42.6", "37.2", "+₹75,430 (+₹7.90)", "KEEP all 4 stores (SBEN01 already profitable)"],
        ["Mumbai", "40.1", "−₹84,422 (−₹9.41)", "36.7", "37.1", "−₹6,086 (−₹0.74)", "KEEP; test 3-store hub (~49 ord/SN)"],
        ["Gurugram", "23.4", "−₹2,65,380 (−₹50.65)", "21.1", "37.7", "−₹2,26,502 (−₹47.92)", "CONSOLIDATE 4 → 2 night hubs"],
        ["Hyderabad", "22.6", "−₹2,63,896 (−₹52.14)", "21.5", "36.3", "−₹2,10,871 (−₹43.85)", "CONSOLIDATE 4 → 2 night hubs"],
    ]
    fin_tbl = [
        [Paragraph(str(c), ParagraphStyle("fc", fontName="DVSans-Bold" if r==0 else "DVSans", fontSize=6.2, leading=7.8, textColor=colors.white if r==0 else colors.HexColor(DARK))) for c in row]
        for r, row in enumerate(fin_raw)
    ]
    el.append(styled_table(fin_tbl, [2.3*cm, 1.8*cm, 2.95*cm, 2.15*cm, 1.35*cm, 2.95*cm, 5.1*cm], font_size=6.2))
    el.append(Spacer(1, 4))

    # 3. Risks & Next Steps side by side
    bottom = Table([[
        Paragraph(
            "<b><font color='#4F46E5'>3. Key Risks &amp; Limitations</font></b><br/>"
            "• <b>Refund sensitivity:</b> Primary CM follows cost_sheet.json (22% of GMV−discount + fee). "
            "Excl. margin on refunded goods: −₹24.36/ord; 100% refund absorbed: −₹34.44/ord.<br/>"
            "• <b>Refund rate gap:</b> Night refund rate is <b>2.72%</b> vs Day 1.81% (1.5× higher).<br/>"
            "• <b>Minor covariate imbalance:</b> Free-delivery users had −3.0 tenure days (p=0.009, SMD=−0.026) and +1.05 pp pre-active rate (SMD=0.031); practically negligible.<br/>"
            "• <b>Consolidation SLA risk:</b> Halving hubs in Gurugram &amp; Hyderabad may pressure the 15-min SLA (currently 80.3% on-time).",
            ParagraphStyle("bs1", fontName="DVSans", fontSize=6.2, leading=8.3, textColor=colors.HexColor(DARK)),
        ),
        Paragraph(
            "<b><font color='#4F46E5'>4. Recommended 30-60-90 Day Next Steps</font></b><br/>"
            "• <b>Day 1–14 (Immediate):</b> Sunset free delivery at night; restore ₹25 fee globally. Eliminates ~₹2.55 L/8-wk subsidy drag.<br/>"
            "• <b>Day 15–45 (Footprint Pilot):</b> Shift Gurugram &amp; Hyderabad from 4 → 2 night hubs (and test 4 → 3 in Mumbai); keep SLA ≥80% within 15 min.<br/>"
            "• <b>Day 30–60 (Margin &amp; Quality):</b> Add ₹299 min-cart / bundle promos to lift night AOV from ₹475 toward ₹575; audit top refunded night SKUs (2.72% → 1.8%).<br/>"
            "• <b>Day 60–90 (Gate Review):</b> Review hubs against 37 ord/SN breakeven; forecast predicts ~14,435 night orders in W17–W20 (MAPE 3.73%).",
            ParagraphStyle("bs2", fontName="DVSans", fontSize=6.2, leading=8.3, textColor=colors.HexColor(DARK)),
        ),
    ]], colWidths=[9.1*cm, 9.5*cm])
    bottom.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BOX", (0, 0), (0, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("BOX", (1, 0), (1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
    ]))
    el.append(bottom)
    el.append(Spacer(1, 2.5))
    el.append(Paragraph(
        "<i>Methodology note: All figures reconciled identically (₹0.00 diff) between Python/Pandas and SQLite across 316,981 delivered orders. "
        "Zero-order store-nights are structurally included via full 16×56 = 896 store-night spine (all 896 had ≥10 orders).</i>",
        ParagraphStyle("ft", fontName="DVSans-Italic", fontSize=5.8, textColor=colors.HexColor(SLATE), alignment=TA_CENTER),
    ))

    doc.build(el)
    return out


def build_data_quality_report(summary, charts, styles):
    out = REP_DIR / "data_quality_report.pdf"
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=1.4*cm, rightMargin=1.4*cm, topMargin=1.3*cm, bottomMargin=1.3*cm)
    dq = summary["data_quality"]
    el = []

    el.append(Paragraph("Zippto Night Owl — Data Quality &amp; Cleaning Audit Report", styles["TitleBig"]))
    el.append(Paragraph("Complete audit trail of raw data profiling, anomalies detected, cleaning rules, row counts, and rationale | Dataset: v1.1 (16 weeks: 3 Aug – 22 Nov 2026)", styles["Subtitle"]))
    el.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor(INDIGO), spaceAfter=8))

    # Funnel chart
    el.append(Image(charts["funnel"], width=17.6*cm, height=5.9*cm))
    el.append(Spacer(1, 6))

    el.append(Paragraph("1. Mandatory Data-Quality Issue Register", styles["H2"]))
    issues = [
        ["#", "Issue Description", "Affected Rows", "Cleaning Method", "Before → After", "Rationale"],
        ["1", "Duplicate order_id rows (only 1,133 are exact full-row dups; 1,547 span app &amp; legacy_pos with differing format/city)",
         "3,702 extra rows\n(3,477 DEL, 123 REF, 102 CAN; 17 test)",
         "Normalize city &amp; IST timestamp first, then deduplicate by order_id keeping canonical 'app' row.",
         "340,249 → 336,547\n(−3,702)",
         "After city &amp; IST normalization, 0 substantive columns differ within any pair. Prevents double-counting GMV/orders."],
        ["2", "Inconsistent city spellings &amp; trailing spaces (13 raw variants incl. 'bengaluru ', 'hyderabad ', 'BLR', 'Bombay', 'Gurgaon', 'Hyd')",
         "102,359 rows\n(30.1% of raw)",
         "Strip whitespace, lowercase, map via canonical dictionary to Bengaluru, Mumbai, Gurugram, Hyderabad.",
         "340,249 → 340,249\n(0 unmapped)",
         "Ensures accurate city aggregation; yields 0 mismatches vs customers, stores, and riders tables."],
        ["3", "Mixed UTC &amp; IST timestamps (source_system='legacy_pos' ends in 'Z', 'app' is local IST)",
         "102,224 raw UTC\n(30.04% of raw)",
         "Parse legacy_pos as UTC then convert +05:30 to Asia/Kolkata; localize app timestamps as IST.",
         "340,249 → 340,249\n(0 invalid)",
         "Required to assign correct IST hour &amp; calendar date before Day/Night or Launch classification."],
        ["4", "Incorrect midnight classification if UTC timestamps are treated as IST",
         "17,710 UTC rows\n(10,206 day→night; 7,504 night→day)",
         "Classify Night = 00:00–03:59:59 IST strictly AFTER timezone conversion.",
         "Reclassified in place\n(0 misclassified)",
         "Naive UTC classification severely distorts night share, rider costs, and store-night allocation."],
        ["5", "Refunds stored as separate negative GMV rows with '-R' order_id suffix &amp; +360 min timestamp offset",
         "10,005 unique\nrefund rows\n(₹33.75 L total)",
         "Never delete refunds! Strip '-R' suffix to join to parent DELIVERED order; inherit parent timestamp &amp; night/day flag.",
         "335,647 → 325,642\n(+10,005 linked)",
         "Prevents refunds counting as delivered orders AND stops 4,303 night/day flips &amp; 33 pre/post flips caused by the 6-hour lag."],
        ["6", "Test / QA orders (is_test=True, customer_id='C_TEST_QA', gmv=₹1.00)",
         "917 raw / 900\nunique after dedup\n(870 DEL, 30 CAN)",
         "Filter out is_test == True (applied consistently in both Python &amp; SQL).",
         "336,547 → 335,647\n(−900)",
         "QA transactions are synthetic ₹1 orders with non-existent customer_id; distort AOV &amp; counts."],
        ["7", "Missing values in promo_code (280,899) and delivered_minutes (18,921)",
         "promo_code: 280,899\ndel_min: 18,921",
         "Fill null promo_code with 'NONE'. Verify all 18,921 null delivered_minutes belong strictly to CANCELLED/REFUNDED (0 null in DELIVERED).",
         "Retained cleanly\n(0 nulls in SLA)",
         "Null promo_code simply means no promo used; cancelled/refund rows legitimately lack delivery duration."],
        ["8", "Invalid / out-of-range timestamps or dates",
         "0 invalid timestamps\n(36 refunds on 23 Nov)",
         "Validate regex &amp; range; confirm 36 rows on 23 Nov 2026 are legitimate +6 hr refunds of 22 Nov night orders.",
         "0 dropped",
         "All delivered orders fall cleanly inside 3 Aug – 22 Nov 2026 (112 days = 16 weeks)."],
        ["9", "Referential integrity (customer, store, rider) &amp; non-night store checks",
         "900 test rows\nmissing customer;\n0 non-test orphans",
         "Validate FK joins to customers (42k), stores (28), riders (240), experiment (42k), and night_enabled flag.",
         "0 non-test\nmismatches",
         "100% of non-test delivered orders match valid customers, stores, riders, and cities; 0 night orders from non-night stores."],
        ["10", "Cancelled orders in delivery-level analysis",
         "8,661 unique\nnon-test cancelled",
         "Retain in orders_all_cleaned.csv / orders_all_clean table; exclude from orders_delivered_clean.",
         "325,642 → 316,981\nDELIVERED orders",
         "Analysis &amp; unit economics mandate delivered orders only; cancelled orders remain auditable."],
        ["11", "Zero-order store-nights risk in fixed-cost allocation",
         "0 actual zero-order\n(all 896 ≥ 10 ord)",
         "Construct full 16 night-enabled stores × 56 nights = 896 store-night spine via CROSS JOIN.",
         "896 store-nights\n= ₹20,60,800",
         "Guarantees ₹2,300/store-night cost is always charged even if filtered or re-run on future sparse data."],
    ]
    tbl_rows = [
        [Paragraph(str(c), ParagraphStyle("dqc", fontName="DVSans-Bold" if r==0 else "DVSans", fontSize=6.1, leading=8.0, textColor=colors.white if r==0 else colors.HexColor(DARK))) for c in row]
        for r, row in enumerate(issues)
    ]
    el.append(styled_table(tbl_rows, [0.78*cm, 4.0*cm, 2.3*cm, 4.1*cm, 2.45*cm, 4.57*cm], font_size=6.1))
    el.append(Spacer(1, 8))

    city_rows = [["Canonical City", "Raw Variants Found in orders.csv", "Raw Row Counts"]]
    grouped = {
        "Bengaluru": [("Bengaluru", 80300), ("bengaluru ", 11624), ("Bangalore", 11578), ("BLR", 11501)],
        "Mumbai": [("Mumbai", 72839), ("Bombay", 15687), ("mumbai", 15577)],
        "Gurugram": [("Gurugram", 42640), ("Gurgaon", 9228), ("gurugram", 9088)],
        "Hyderabad": [("Hyderabad", 42111), ("hyderabad ", 9041), ("Hyd", 9035)],
    }
    for k, vs in grouped.items():
        city_rows.append([k, ", ".join([repr(x[0]) for x in vs]), f"{sum(x[1] for x in vs):,} ({', '.join(str(x[1]) for x in vs)})"])
    el.append(KeepTogether([
        Paragraph("2. Raw City Spelling Normalization Map", styles["H2"]),
        styled_table(city_rows, [2.8*cm, 7.6*cm, 7.8*cm], font_size=7.0),
    ]))
    el.append(Spacer(1, 8))

    el.append(Paragraph("3. Independent Python vs SQLite Reconciliation", styles["H2"]))
    ver = summary["business_questions"]["verification"]
    ver_rows = [
        ["Check Metric", "Python (Pandas)", "SQLite (SQL)", "Absolute Difference", "Status"],
        ["Final Delivered Orders (16 wks)", f"{ver['row_count_delivered_py']:,}", f"{ver['row_count_delivered_sql']:,}", "0", "PASS"],
        ["Total Gross GMV (INR)", "—", "—", f"₹{ver['sum_diff_gmv']:.6f}", "PASS"],
        ["Total Refunds (INR)", "—", "—", f"₹{ver['sum_diff_refund_amount']:.6f}", "PASS"],
        ["Total Net GMV (INR)", "—", "—", f"₹{ver['sum_diff_net_gmv']:.6f}", "PASS"],
        ["Total Net Revenue (INR)", "—", "—", f"₹{ver['sum_diff_net_revenue']:.6f}", "PASS"],
        ["Total Contribution Margin (INR)", "—", "—", f"₹{ver['sum_diff_contribution_margin']:.6f}", "PASS"],
    ]
    el.append(styled_table(ver_rows, [5.6*cm, 3.2*cm, 3.2*cm, 3.6*cm, 2.6*cm], font_size=7.4, header_bg=EMERALD))

    doc.build(el)
    return out


def build_final_business_report(summary, answers, city_econ, hb_econ, exp_res, weekly_nov, store_perf, charts, styles):
    out = REP_DIR / "final_business_report.pdf"
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=1.4*cm, rightMargin=1.4*cm, topMargin=1.2*cm, bottomMargin=1.2*cm)
    el = []

    # Cover / Title Header
    cover = Table([[Paragraph(
        "<b>ZIPPTO — NIGHT OWL EXPERIMENT</b><br/>"
        "<font size='11' color='#E0E7FF'>End-to-End Business Analytics Report: Viability of Midnight-to-4 AM Delivery &amp; Free-Delivery Experiment</font><br/>"
        "<font size='8' color='#CBD5E1'>Prepared by Senior Data &amp; Product Analytics | 16 Weeks: 3 Aug – 22 Nov 2026 | Launch: 28 Sep 2026 (Week 9)</font>",
        ParagraphStyle("cov", fontName="DVSans-Bold", fontSize=16.5, leading=20, textColor=colors.white),
    )]], colWidths=[18.2*cm])
    cover.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(DARK)),
        ("LEFTPADDING", (0, 0), (-1, -1), 16),
        ("RIGHTPADDING", (0, 0), (-1, -1), 16),
        ("TOPPADDING", (0, 0), (-1, -1), 18),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 18),
    ]))
    el.append(cover)
    el.append(Spacer(1, 10))

    # Executive Summary
    el.append(Paragraph("1. Executive Summary", styles["H2"]))
    el.append(Paragraph(
        "Zippto launched <b>Night Owl</b> (00:00–04:00 IST grocery delivery) across 16 dark stores (4 each in Bengaluru, Mumbai, Gurugram, and Hyderabad) "
        "on 28 September 2026, paired with a randomised free-delivery experiment (n = 42,000 customers: 21,098 free-delivery vs 20,902 control paying ₹25). "
        "Across 8 launch weeks, Zippto fulfilled <b>29,343 night orders</b> (16.89% of post-launch volume) generating <b>₹1.39 Cr gross GMV</b>. "
        "On a blended basis, night operations posted a contribution margin of <b>−₹21.52/order (−₹6.32 L total)</b> versus Day's <b>+₹97.17/order (+₹1.40 Cr)</b>. "
        "Critically, <b>night unit economics are NOT fundamentally broken</b>: variable CM is <b>+₹48.71/order blended</b> and <b>+₹61.99/order at the ₹25 fee</b>. "
        "Losses stem from (1) low store-night density in Gurugram and Hyderabad against a fixed ₹2,300/store-night cost, and "
        "(2) free delivery, which created a textbook <b>novelty effect</b> that decayed from <b>+36.6% in Launch Week 1 to −0.03% in Launch Week 8</b> "
        "while destroying <b>₹2.55 L in variable CM</b>. Our recommendation is <b>CONTINUE WITH TARGETED CHANGES</b>.",
        styles["Body"],
    ))
    el.append(Image(charts["volume"], width=18.0*cm, height=6.6*cm))
    el.append(Spacer(1, 4))

    # Section 2: All 12 Business Questions
    el.append(PageBreak())
    el.append(Paragraph("2. Complete Answer Table — All 12 Business Questions", styles["H2"]))
    el.append(Paragraph("All answers derived from cleaned, delivered orders with IST timestamps, parent-linked refunds, and full 896 store-night fixed-cost allocation. Reconciled with ₹0.00 diff between Python and SQLite.", styles["Body"]))
    q_data = [["#", "Question", "Verified Answer", "Methodology / SQL Summary"]]
    for _, r in answers.iterrows():
        q_data.append([
            str(r["q_num"]),
            Paragraph(str(r["question"]), styles["BodySmall"]),
            Paragraph(f"<b>{r['answer']}</b>", styles["BodySmall"]),
            Paragraph(str(r["methodology"]), styles["BodySmall"]),
        ])
    el.append(styled_table(q_data, [0.7*cm, 5.2*cm, 5.1*cm, 7.2*cm], font_size=6.7))
    el.append(Spacer(1, 8))

    # Section 3: Unit Economics
    el.append(PageBreak())
    el.append(Paragraph("3. Unit Economics &amp; City / Store Profitability", styles["H2"]))
    el.append(Paragraph(
        "Formula per <i>cost_sheet.json</i>: <b>Net Revenue = 22% × (GMV − Discount) + Delivery Fee</b>. "
        "<b>Contribution Margin = Net Revenue − Rider Cost (by IST hour) − ₹7 Packaging − ₹2,300/store-night</b> "
        "(applied to all 16 night-enabled stores × 56 post-launch nights = <b>896 store-nights = ₹20,60,800</b>). "
        "Note: all 896 store-nights had ≥10 orders (min = 10), and the SQL/Python spine explicitly supports zero-order store-nights.",
        styles["Body"],
    ))
    el.append(Image(charts["ue_comp"], width=17.4*cm, height=7.0*cm))
    el.append(Spacer(1, 5))
    el.append(Image(charts["city_night"], width=18.0*cm, height=7.0*cm))
    el.append(Spacer(1, 6))

    # Refund Sensitivity + Hour Band Table
    el.append(Paragraph("<b>Refund Treatment Sensitivity (Post-Launch CM per Order)</b>", styles["Body"]))
    sens_rows = [
        ["Band", "Orders", "Primary (cost_sheet.json)", "Excl. Margin on Refunded GMV", "100% Refund Absorbed"],
        ["Day", "144,383", "+₹97.17 (+₹1.40 Cr)", "+₹94.88 (+₹1.37 Cr)", "+₹86.76 (+₹1.25 Cr)"],
        ["Night", "29,343", "−₹21.52 (−₹6.32 L)", "−₹24.36 (−₹7.15 L)", "−₹34.44 (−₹10.11 L)"],
    ]
    el.append(styled_table(sens_rows, [2.4*cm, 2.4*cm, 4.4*cm, 4.7*cm, 4.3*cm], font_size=7.4))
    el.append(Spacer(1, 6))
    el.append(Image(charts["service"], width=17.2*cm, height=6.2*cm))

    # Section 4: Experiment Analysis
    el.append(PageBreak())
    el.append(Paragraph("4. Free-Delivery Experiment &amp; Novelty Effect Analysis", styles["H2"]))
    exp_s = summary["experiment"]
    el.append(Paragraph(
        f"<b>Population:</b> Intention-to-Treat (ITT) across all <b>42,000 assigned customers</b> ({exp_s['n_free_delivery']:,} free_delivery vs {exp_s['n_control']:,} control), "
        f"including zero-order users. <b>Randomization Checks:</b> SRM χ² p = {exp_s['srm_p_value']:.4f} (PASS); City balance χ² p = {exp_s['city_balance_p_value']:.4f} (PASS); "
        "Pre-experiment orders/user (3.4076 vs 3.4141, p = 0.8257, PASS); Pre-experiment GMV/user (₹1,961.78 vs ₹1,972.91, p = 0.5337, PASS). "
        "Two minor imbalances flagged: account tenure (−2.95 days, p = 0.0088, SMD = −0.026) and pre-active rate (+1.05 pp, p = 0.0017, SMD = 0.031) — practically negligible at n = 42,000.",
        styles["Body"],
    ))
    er_rows = [["Metric", "Free Delivery", "Control", "Abs Diff", "95% CI", "Lift %", "p-value"]]
    for _, r in exp_res.head(11).iterrows():
        p_str = "<0.0001" if r["p_value"] < 0.0001 else f"{r['p_value']:.4f}"
        lift_str = f"{r['pct_lift']:+.2f}%" if pd.notna(r["pct_lift"]) else "—"
        er_rows.append([
            Paragraph(str(r["metric"]), styles["BodySmall"]),
            f"{r['free_delivery']:.4f}",
            f"{r['control']:.4f}",
            f"{r['abs_diff']:+.4f}",
            f"[{r['ci_95_low']:.3f}, {r['ci_95_high']:.3f}]",
            lift_str,
            p_str,
        ])
    el.append(styled_table(er_rows, [5.6*cm, 2.0*cm, 1.9*cm, 1.9*cm, 3.0*cm, 1.9*cm, 1.9*cm], font_size=6.6))
    el.append(Spacer(1, 6))
    el.append(Image(charts["novelty"], width=17.8*cm, height=7.0*cm))
    el.append(Spacer(1, 4))
    el.append(Paragraph(
        "<b>Novelty Conclusion:</b> While overall ITT night orders/user rose +14.86% (Mann-Whitney U test confirms p &lt; 0.0001), "
        "weekly lift collapsed monotonically at <b>−4.26 percentage points/week (R² = 0.815, p = 0.0022)</b>, becoming statistically indistinguishable "
        "from zero in Launch Week 7 (+7.47%, p = 0.062) and disappearing entirely in Launch Week 8 (−0.03%, p = 0.994). "
        "Meanwhile, <b>night conversion rate did NOT increase significantly</b> (21.53% vs 21.18%, p = 0.377) — meaning free delivery mostly "
        "pulled forward orders among existing night shoppers at a net variable CM loss of <b>−₹2,55,349 (−₹117.94 per incremental order)</b>.",
        styles["Body"],
    ))

    # Section 5: Bonus Analysis
    el.append(PageBreak())
    el.append(Paragraph("5. Bonus Analyses: Day-Order Spillover &amp; 4-Week Demand Forecast", styles["H2"]))
    ba = summary["bonus"]["bonus_a_day_spillover"]
    el.append(Paragraph(
        f"<b>A. Do Night Users Order More During Daytime?</b> Unadjusted post-launch day orders are virtually identical: "
        f"night users averaged <b>{ba['night_users_avg_post_day_orders']:.4f}</b> day orders vs non-night users <b>{ba['non_night_users_avg_post_day_orders']:.4f}</b> (p = {ba['raw_p_value']:.4f}). "
        f"Controlling for pre-launch order frequency, city, and experiment group via HC3-robust OLS (R² = {ba['ols_r_squared']:.3f}) yields an effect of "
        f"<b>{ba['ols_controlled_effect_is_night_user']:+.4f} day orders</b> (95% CI [{ba['ols_ci_low']:.4f}, {ba['ols_ci_high']:.4f}], p = {ba['ols_controlled_p_value']:.4f}). "
        "<b>Interpretation:</b> Night orders do NOT cannibalize daytime orders (they are genuinely additive), though being a night shopper does not drive extra daytime frequency either.",
        styles["Body"],
    ))
    el.append(Spacer(1, 4))
    bb = summary["bonus"]["bonus_b_demand_forecast"]
    el.append(Paragraph(
        f"<b>B. Four-Week Night Demand Forecast (Weeks 17–20: 23 Nov – 20 Dec 2026):</b> "
        f"Using <b>{bb['model']}</b> trained on all 56 post-launch days (validated on a 14-day holdout achieving <b>MAPE = {bb['holdout_validation_14d']['mape_pct']:.2f}%</b>, "
        f"MAE = {bb['holdout_validation_14d']['mae']:.1f} orders/day), projected 4-week demand is <b>{bb['total_forecast_4wk_orders']:,.0f} night orders</b> "
        f"(95% PI: [{bb['total_forecast_4wk_ci95'][0]:,.0f}, {bb['total_forecast_4wk_ci95'][1]:,.0f}]), averaging <b>{bb['avg_daily_forecast']:.1f} orders/day</b> "
        f"(vs {bb['avg_daily_historical']:.1f} historical). <i>Limitations:</i> 56 days cannot capture annual seasonality (holidays, New Year's Eve, weather), "
        "nor structural changes if Zippto ends free delivery or consolidates stores.",
        styles["Body"],
    ))
    el.append(Image(charts["forecast"], width=18.0*cm, height=6.6*cm))
    el.append(Spacer(1, 8))

    # Section 6: AI Judgment Section
    el.append(Paragraph("6. AI Judgment &amp; Independent Verification", styles["H2"]))
    ai_rows = [
        ["Area", "Details (Transparent Documentation — No Fabricated Claims)"],
        ["Where AI Assisted", "Writing modular ETL scripts (clean_data.py), SQLite schema &amp; CTE queries, Streamlit UI layout, "
         "ReportLab PDF generation, matplotlib/Plotly charting, and statistical test boilerplate (Welch's t-test, OLS, SARIMAX)."],
        ["Independent Verification", "Every core KPI and all 12 business questions were cross-checked between two independent implementations: "
         "(1) Python/Pandas CSV pipeline and (2) raw-to-clean SQLite SQL execution (sql/cleaning.sql + sql/business_questions.sql). "
         "All totals reconciled to ₹0.00 absolute difference across 316,981 rows. Non-parametric checks (Mann-Whitney U) corroborated Welch's t-tests."],
        ["Real Error Caught\n&amp; Fixed #1\n(Refund Linkage)", "During initial profiling, the first script joined REFUNDED rows directly on order_id == order_id "
         "and returned <b>0 matched pairs</b>. Inspecting non-standard order IDs revealed the '-R' suffix (e.g., O0203718-R) and an exact +360 min timestamp lag. "
         "Fixing the join to base_order_id = REPLACE(order_id, '-R', '') linked 10,005 / 10,005 refunds cleanly and prevented 4,303 night/day misattributions."],
        ["Real Error Caught\n&amp; Fixed #2\n(Code Ordering)", "In the first execution of build_db_and_analyze.py, slicing nu/nnu happened before creating the "
         "day_order_change column, causing a KeyError at runtime. The bug was detected immediately, fixed by moving the slice after feature creation, and re-verified end-to-end."],
        ["Naive-Trap Avoided\n(Fuzzy Duplicates)", "Using standard pandas df.drop_duplicates() would have caught only 1,133 exact duplicates instead of 3,702 true duplicate "
         "order_ids — missing 1,547 cross-system (app + legacy_pos) duplicates whose timestamps and city spellings differed prior to normalization."],
    ]
    el.append(styled_table(
        [[Paragraph(str(c), ParagraphStyle("aic", fontName="DVSans-Bold" if r==0 or idx==0 else "DVSans", fontSize=6.8, leading=9.2, textColor=colors.white if r==0 else colors.HexColor(DARK))) for idx, c in enumerate(row)] for r, row in enumerate(ai_rows)],
        [3.4*cm, 14.8*cm],
        font_size=7.1,
    ))

    doc.build(el)
    return out


def main():
    summary, answers, city_econ, hb_econ, exp_res, weekly_nov, forecast, store_perf, orders = load_inputs()
    print("Generating charts...")
    charts = make_charts(summary, city_econ, hb_econ, weekly_nov, forecast, store_perf, orders)
    print("Building cfo_memo.pdf...")
    p1 = build_cfo_memo(summary, charts, base_styles())
    print("Building data_quality_report.pdf...")
    p2 = build_data_quality_report(summary, charts, base_styles())
    print("Building final_business_report.pdf...")
    p3 = build_final_business_report(summary, answers, city_econ, hb_econ, exp_res, weekly_nov, store_perf, charts, base_styles())
    print("Done:", p1, p2, p3)


if __name__ == "__main__":
    main()
