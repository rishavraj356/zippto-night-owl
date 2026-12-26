# Zippto – Night Owl Experiment Analytics

End-to-end business analytics project evaluating whether **midnight-to-4 AM (IST) grocery delivery** is commercially viable and whether **free delivery** builds sustainable customer habits.

> **Recommendation:** **Continue with targeted changes.** Immediately sunset night free delivery (restore the ₹25 fee), retain Bengaluru (profitable at ₹25 fee) and Mumbai (breakeven / optimize 4 → 3 stores), and consolidate Gurugram & Hyderabad from 4 → 2 night dark-store hubs.

## Key Headline Findings (Cleaned Post-Launch Data: 28 Sep – 22 Nov 2026)

| Metric | Result |
|---|---|
| Delivered orders (all 16 weeks, cleaned) | **316,981** (from 340,249 raw rows) |
| Post-launch Night Share (00:00–04:00 IST) | **16.89%** (29,343 / 173,726 orders) |
| Night vs Day AOV (GMV) | **₹475.08** vs **₹575.30** |
| Night vs Day On-Time Delivery % | **80.31%** (15 min SLA) vs **66.58%** (10 min SLA) |
| Night vs Day Contribution Margin / Order | **−₹21.52** (−₹6.32 L) vs **+₹97.17** (+₹1.40 Cr) |
| Night Variable CM / Order (pre-fixed store cost) | **+₹48.71** blended (**+₹61.99** at ₹25 fee) |
| Worst City Night CM / Order | **Hyderabad: −₹52.14/order** (Gurugram: −₹50.65) |
| Night Repeat Rate (≥2 night orders) | **85.72%** (7,687 / 8,968 night customers) |
| Refund Rate (Night vs Day, parent-linked) | **2.72%** vs **1.81%** |
| Duplicate Order Rows Removed | **3,702** (vs 1,133 naive exact full-row dups) |
| Raw Rows Stamped in UTC (`legacy_pos`) | **102,224** (30.04% of raw rows) |
| Free-Delivery Lift (Overall ITT) | **+14.86%** (0.7467 vs 0.6501 night orders/user) |
| **Novelty Effect (LW1 → LW8)** | **+36.57% → −0.03%** (`−4.26 pp/wk, p = 0.0022`) |
| 4-Week Night Demand Forecast (W17–W20) | **14,435 orders** (14-day holdout MAPE = **3.73%**) |

## Repository Structure

```text
zippto-night-owl/
├── data/
│   ├── raw/                     # Downloaded dataset (gitignored if large)
│   └── cleaned/                 # Cleaned CSVs & Parquet + store_nights spine
├── notebooks/
│   └── zippto_analysis.ipynb    # Reproducible end-to-end executed notebook
├── sql/
│   ├── cleaning.sql             # Raw -> cleaned SQLite pipeline
│   ├── business_questions.sql   # All 12 business questions in pure SQL
│   └── experiment_analysis.sql  # ITT experiment & weekly novelty SQL
├── dashboard/
│   ├── app.py                   # Interactive Streamlit + Read-Only SQL assistant
│   └── requirements.txt
├── reports/
│   ├── cfo_memo.pdf             # 1-page executive CFO decision memo
│   ├── data_quality_report.pdf  # Complete data quality & cleaning audit
│   └── final_business_report.pdf# Full analytical report + AI judgment
├── outputs/
│   ├── answer_table.csv
│   ├── city_economics.csv
│   ├── hour_band_economics.csv
│   ├── store_night_economics.csv
│   ├── experiment_results.csv
│   ├── weekly_novelty.csv
│   ├── demand_forecast.csv
│   ├── data_quality_summary.json
│   └── analysis_summary.json
├── src/                         # Reproducible Python scripts
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup & Reproduction

```bash
# 1. Create virtual environment & install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Download raw dataset into data/raw/
curl -fsSL -o data/raw/zippto_night_owl_v1.1.zip \
  https://d2ufls9ug2ki79.cloudfront.net/uploaded/1797833337810-zippto_night_owl_v1.1.zip
unzip -o data/raw/zippto_night_owl_v1.1.zip -d data/raw/

# 3. Run data cleaning, SQLite build & verification, and analysis
python src/clean_data.py
python src/build_db_and_analyze.py

# 4. Generate charts and all 3 PDF reports
python src/generate_reports.py

# 5. Launch the interactive Streamlit dashboard
streamlit run dashboard/app.py
```

## Data Quality Highlights

- **Cross-system duplicates:** Naive `df.drop_duplicates()` detects only `1,133` rows. Normalizing city spellings and UTC→IST timestamps first exposes **`3,702`** true duplicate `order_id` rows (`1,547` pairs spanning `app` and `legacy_pos`).
- **Refund linkage & 6-hour lag trap:** Refund rows carry an `-R` suffix (e.g., `O0203718-R`) and are stamped **exactly 360 minutes (6 hours)** after the parent delivered order. Linking them back to the parent order prevents **`4,303` night/day misattributions** and **`33` pre/post-launch flips**.
- **Zero-order store-nights:** Fixed night store operating cost (`₹2,300/store-night`) is allocated across a full `16 × 56 = 896` store-night spine (`₹20,60,800` total) using `CROSS JOIN` so zero-order nights are always accounted for.
- **SQL vs Python Reconciliation:** All totals (`delivered_orders`, `gmv`, `refund_amount`, `net_gmv`, `net_revenue`, `contribution_margin`) reconcile with **`₹0.00` difference** between Pandas and SQLite.

## Deployment Status

- **GitHub Repository:** https://github.com/rishavraj356/zippto-night-owl
- Local project, SQLite database, executed notebook, PDF reports, and Streamlit dashboard are built and verified locally.
- **Streamlit Community Cloud:** Ready to deploy (`dashboard/app.py` with compact cleaned datasets and DuckDB fallback); public dashboard URL pending deployment.
