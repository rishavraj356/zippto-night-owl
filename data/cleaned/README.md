# Cleaned Datasets

This directory tracks compact cleaned artifacts (~23 MB total) so the Streamlit dashboard (`dashboard/app.py`) can run on Streamlit Community Cloud without downloading or rebuilding the raw dataset:

| File | Size | Rows | Description |
|---|---|---|---|
| `orders_delivered_cleaned.parquet` | 21 MB | 316,981 | Cleaned delivered orders across all 16 weeks (IST timestamps, deduplicated, linked refunds, contribution margins). |
| `customers_cleaned.csv` | 1.1 MB | 42,000 | Normalized customer dimension (`customer_id`, `city`, `signup_date`). |
| `experiment_assignment_cleaned.csv` | 1.2 MB | 42,000 | Night free-delivery experiment assignments (`customer_id`, `experiment_group`, `assigned_at`). |
| `store_nights.csv` | 46 KB | 896 | Full 16 stores × 56 post-launch nights spine (`night_store_cost_inr = ₹2,300/store-night`). |

Larger intermediate CSVs (`orders_all_cleaned.csv`, `orders_delivered_cleaned.csv`, `refunds_cleaned.csv`, etc.) and `data/zippto.db` are gitignored. To regenerate all cleaned artifacts from scratch, follow the setup steps in the root [README](../../README.md):

```bash
python src/clean_data.py
python src/build_db_and_analyze.py
```
