"""
Data cleaning pipeline for Zippto Night Owl Experiment.

Produces:
- data/cleaned/orders_all_cleaned.csv         (all non-test, deduplicated rows: DELIVERED, CANCELLED, REFUNDED)
- data/cleaned/orders_delivered_cleaned.csv   (delivered orders enriched with refund info, dimensions, IST time, unit economics)
- data/cleaned/orders_delivered_cleaned.parquet (fast format for Streamlit)
- data/cleaned/refunds_cleaned.csv            (deduplicated refund rows linked to parent delivered order)
- data/cleaned/store_nights.csv               (complete 16 night-enabled stores x 56 nights spine)
- data/cleaned/customers_cleaned.csv
- data/cleaned/stores_cleaned.csv
- data/cleaned/riders_cleaned.csv
- data/cleaned/experiment_assignment_cleaned.csv
- data/cleaned/cost_rider_by_hour.csv
- outputs/data_quality_summary.json           (exact row counts & audit trail for every cleaning step)
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
CLEAN_DIR = ROOT / "data" / "cleaned"
OUT_DIR = ROOT / "outputs"

CLEAN_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

LAUNCH_TS = pd.Timestamp("2026-09-28 00:00:00", tz="Asia/Kolkata")
START_TS = pd.Timestamp("2026-08-03 00:00:00", tz="Asia/Kolkata")
END_DATE = pd.Timestamp("2026-11-22").date()

CITY_MAP = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "blr": "Bengaluru",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "mum": "Mumbai",
    "gurugram": "Gurugram",
    "gurgaon": "Gurugram",
    "ggn": "Gurugram",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
}


def parse_mixed_timestamps_to_ist(df: pd.DataFrame) -> pd.Series:
    """Convert mixed UTC (legacy_pos, ISO-8601 Z) and IST (app) timestamps to Asia/Kolkata."""
    is_utc = (df["source_system"] == "legacy_pos") | df["created_at"].fillna("").str.endswith("Z")
    ts_utc = pd.to_datetime(df.loc[is_utc, "created_at"], errors="coerce", utc=True).dt.tz_convert("Asia/Kolkata")
    ts_ist = pd.to_datetime(df.loc[~is_utc, "created_at"], errors="coerce").dt.tz_localize("Asia/Kolkata")
    return pd.concat([ts_utc, ts_ist]).reindex(df.index)


def assign_hour_band(hour: pd.Series) -> pd.Series:
    conds = [
        hour.between(0, 3),
        hour.between(4, 7),
        hour.between(8, 11),
        hour.between(12, 15),
        hour.between(16, 19),
        hour.between(20, 23),
    ]
    labels = ["00-04 Night", "04-08 Early", "08-12 Morning", "12-16 Afternoon", "16-20 Evening", "20-24 Late Evening"]
    return pd.Series(np.select(conds, labels, default="Unknown"), index=hour.index)


def run_cleaning():
    # 1. Load raw files
    orders_raw = pd.read_csv(
        RAW_DIR / "orders.csv",
        dtype={
            "order_id": str,
            "customer_id": str,
            "store_id": str,
            "rider_id": str,
            "city": str,
            "created_at": str,
            "source_system": str,
            "status": str,
            "promo_code": str,
        },
    )
    customers = pd.read_csv(RAW_DIR / "customers.csv", dtype=str)
    stores = pd.read_csv(RAW_DIR / "stores.csv", dtype={"store_id": str, "city": str})
    riders = pd.read_csv(RAW_DIR / "riders.csv", dtype=str)
    exp = pd.read_csv(RAW_DIR / "experiment_assignment.csv", dtype=str)
    rider_cost = pd.read_csv(RAW_DIR / "cost_rider_by_hour.csv")
    with open(RAW_DIR / "cost_sheet.json") as f:
        cost_sheet = json.load(f)

    dq = {}
    dq["raw_orders_rows"] = int(len(orders_raw))
    dq["raw_status_counts"] = orders_raw["status"].value_counts().to_dict()
    dq["raw_city_variants"] = {k: int(v) for k, v in orders_raw["city"].value_counts(dropna=False).items()}

    # 2. Measure missing values & invalid values in raw
    dq["raw_nulls"] = {k: int(v) for k, v in orders_raw.isna().sum().items()}
    dq["raw_utc_rows"] = int((orders_raw["source_system"] == "legacy_pos").sum())
    dq["raw_utc_ends_z_rows"] = int(orders_raw["created_at"].str.endswith("Z").sum())
    dq["raw_ist_rows"] = int((orders_raw["source_system"] == "app").sum())

    # 3. Standardize city names
    df = orders_raw.copy()
    raw_city_clean_matches = df["city"].isin(["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"])
    dq["city_spelling_rows_changed"] = int((~raw_city_clean_matches).sum())
    df["city_raw"] = df["city"]
    df["city"] = df["city"].str.strip().str.lower().map(CITY_MAP)
    dq["unmapped_cities"] = int(df["city"].isna().sum())

    # 4. Parse mixed UTC/IST timestamps into IST
    df["is_utc_raw"] = df["source_system"] == "legacy_pos"
    df["ts_ist"] = parse_mixed_timestamps_to_ist(df)
    dq["invalid_timestamps"] = int(df["ts_ist"].isna().sum())

    # Compute UTC->IST day/night reclassification impact (on raw UTC rows)
    utc_sub = df[df["is_utc_raw"]].copy()
    naive_hr = pd.to_datetime(utc_sub["created_at"]).dt.hour
    ist_hr = utc_sub["ts_ist"].dt.hour
    dq["utc_naive_day_actual_night"] = int((~naive_hr.between(0, 3) & ist_hr.between(0, 3)).sum())
    dq["utc_naive_night_actual_day"] = int((naive_hr.between(0, 3) & ~ist_hr.between(0, 3)).sum())
    dq["utc_total_reclassified"] = dq["utc_naive_day_actual_night"] + dq["utc_naive_night_actual_day"]

    # Track naive exact full-row duplicates vs true order_id duplicates
    dq["naive_exact_full_row_dups"] = int(orders_raw.duplicated(keep="first").sum())

    # 5. Deduplicate by order_id (prioritize canonical 'app' IST row deterministically, or clean city match)
    # Note: after normalizing city & IST, 0 substantive columns differ within any duplicate group.
    df["_prefer_app"] = (df["source_system"] == "app").astype(int)
    df["_prefer_clean_city"] = df["city_raw"].isin(["Bengaluru", "Mumbai", "Gurugram", "Hyderabad"]).astype(int)
    df = df.sort_values(
        by=["order_id", "_prefer_app", "_prefer_clean_city"],
        ascending=[True, False, False],
    )
    rows_before_dedup = len(df)
    dup_mask = df.duplicated(subset=["order_id"], keep="first")
    removed_dups = df[dup_mask].copy()
    dq["dup_removed_total"] = int(len(removed_dups))
    dq["dup_removed_by_status"] = {k: int(v) for k, v in removed_dups["status"].value_counts().items()}
    dq["dup_removed_is_test"] = int(removed_dups["is_test"].sum())
    dq["dup_removed_non_test"] = int((~removed_dups["is_test"]).sum())
    dq["dup_removed_mixed_source_pairs"] = int(
        (df[df.duplicated(subset=["order_id"], keep=False)].groupby("order_id")["source_system"].nunique() > 1).sum()
    )
    df = df[~dup_mask].drop(columns=["_prefer_app", "_prefer_clean_city"]).copy()
    dq["rows_after_dedup"] = int(len(df))
    assert rows_before_dedup - dq["dup_removed_total"] == dq["rows_after_dedup"]

    # 6. Check referential integrity BEFORE removing test orders
    dq["raw_missing_customer_test"] = int((df["is_test"] & ~df["customer_id"].isin(customers["customer_id"])).sum())
    dq["raw_missing_customer_nontest"] = int((~df["is_test"] & ~df["customer_id"].isin(customers["customer_id"])).sum())
    dq["raw_missing_store"] = int((~df["store_id"].isin(stores["store_id"])).sum())
    dq["raw_missing_rider"] = int((~df["rider_id"].isin(riders["rider_id"])).sum())

    # 7. Remove test orders (is_test == True)
    rows_before_test = len(df)
    test_rows = df[df["is_test"]].copy()
    dq["test_removed_after_dedup"] = int(len(test_rows))
    dq["test_removed_raw"] = int(orders_raw["is_test"].sum())
    dq["test_removed_by_status_after_dedup"] = {k: int(v) for k, v in test_rows["status"].value_counts().items()}
    df = df[~df["is_test"]].copy()
    dq["rows_after_test_removal"] = int(len(df))
    assert rows_before_test - dq["test_removed_after_dedup"] == dq["rows_after_test_removal"]

    # Check city mismatches vs dimensions on cleaned non-test rows
    dim_chk = (
        df[["order_id", "customer_id", "store_id", "rider_id", "city"]]
        .merge(customers[["customer_id", "city"]].rename(columns={"city": "c_city"}), on="customer_id", how="left")
        .merge(stores[["store_id", "city"]].rename(columns={"city": "s_city"}), on="store_id", how="left")
        .merge(riders[["rider_id", "city"]].rename(columns={"city": "r_city"}), on="rider_id", how="left")
    )
    dq["city_mismatch_store"] = int((dim_chk["city"] != dim_chk["s_city"]).sum())
    dq["city_mismatch_customer"] = int((dim_chk["city"] != dim_chk["c_city"]).sum())
    dq["city_mismatch_rider"] = int((dim_chk["city"] != dim_chk["r_city"]).sum())

    # Extract IST time features
    df["order_ts_ist"] = df["ts_ist"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df["order_date_ist"] = df["ts_ist"].dt.strftime("%Y-%m-%d")
    df["order_hour_ist"] = df["ts_ist"].dt.hour.astype(int)
    df["day_of_week"] = df["ts_ist"].dt.day_name()
    df["week_num"] = (((df["ts_ist"] - START_TS).dt.days) // 7 + 1).astype(int)
    df["is_night"] = df["order_hour_ist"].between(0, 3).astype(int)
    df["day_night"] = np.where(df["is_night"] == 1, "Night", "Day")
    df["is_post_launch"] = (df["ts_ist"] >= LAUNCH_TS).astype(int)
    df["period"] = np.where(df["is_post_launch"] == 1, "Post-Launch", "Pre-Launch")
    df["hour_band"] = assign_hour_band(df["order_hour_ist"])
    df["base_order_id"] = df["order_id"].str.replace(r"-R$", "", regex=True)

    # Save all cleaned non-test rows (DELIVERED + CANCELLED + REFUNDED)
    dq["all_cleaned_status_counts"] = {k: int(v) for k, v in df["status"].value_counts().items()}
    df_all_out = df.drop(columns=["ts_ist"])
    df_all_out.to_csv(CLEAN_DIR / "orders_all_cleaned.csv", index=False)

    # 8. Separate DELIVERED, CANCELLED, REFUNDED
    cancelled = df[df["status"] == "CANCELLED"].copy()
    dq["cancelled_removed_for_delivered_table"] = int(len(cancelled))

    refunds = df[df["status"] == "REFUNDED"].copy()
    delivered = df[df["status"] == "DELIVERED"].copy()
    dq["refund_rows_separated"] = int(len(refunds))
    dq["delivered_orders_final"] = int(len(delivered))
    dq["delivered_by_period"] = {k: int(v) for k, v in delivered["period"].value_counts().items()}
    dq["delivered_post_by_day_night"] = {
        k: int(v) for k, v in delivered.loc[delivered["is_post_launch"] == 1, "day_night"].value_counts().items()
    }

    # Check refund linkage & timestamp shift
    ref_agg = (
        refunds.groupby("base_order_id", as_index=False)
        .agg(
            refund_order_id=("order_id", "first"),
            refund_amount=("gmv", lambda s: round(float(-s.sum()), 2)),
            refund_count=("order_id", "count"),
            refund_ts_ist=("order_ts_ist", "first"),
            refund_hour_ist=("order_hour_ist", "first"),
            refund_is_night=("is_night", "first"),
            refund_is_post_launch=("is_post_launch", "first"),
        )
    )
    dq["orphan_refunds"] = int((~ref_agg["base_order_id"].isin(delivered["order_id"])).sum())

    # Enrich delivered orders with linked refund info, dimensions, experiment group
    delivered = delivered.merge(ref_agg, left_on="order_id", right_on="base_order_id", how="left", suffixes=("", "_ref"))
    delivered["base_order_id"] = delivered["order_id"]
    delivered["refund_amount"] = delivered["refund_amount"].fillna(0.0).round(2)
    delivered["refund_count"] = delivered["refund_count"].fillna(0).astype(int)
    delivered["has_refund"] = (delivered["refund_count"] > 0).astype(int)
    delivered["net_gmv"] = (delivered["gmv"] - delivered["refund_amount"]).round(2)

    # Audit refund timestamp flip (parent order vs refund timestamp)
    ref_linked = delivered[delivered["has_refund"] == 1]
    dq["refunds_night_day_flipped_if_unlinked"] = int((ref_linked["is_night"] != ref_linked["refund_is_night"]).sum())
    dq["refunds_pre_post_flipped_if_unlinked"] = int((ref_linked["is_post_launch"] != ref_linked["refund_is_post_launch"]).sum())
    dq["refunds_total_amount_all"] = round(float(ref_linked["refund_amount"].sum()), 2)
    dq["refunds_full_count"] = int(np.isclose(ref_linked["refund_amount"], ref_linked["gmv"], atol=0.02).sum())
    dq["refunds_partial_count"] = int(len(ref_linked) - dq["refunds_full_count"])

    # Join stores, customers, experiment assignment, rider cost
    delivered = delivered.merge(
        stores[["store_id", "night_enabled"]], on="store_id", how="left"
    ).merge(
        customers[["customer_id", "signup_date"]], on="customer_id", how="left"
    ).merge(
        exp[["customer_id", "experiment_group", "assigned_at"]], on="customer_id", how="left"
    ).merge(
        rider_cost.rename(columns={"hour": "order_hour_ist"}), on="order_hour_ist", how="left"
    )

    # On-time delivery metric
    delivered["is_on_time"] = (delivered["delivered_minutes"] <= delivered["promised_minutes"]).astype(int)
    delivered["promo_code"] = delivered["promo_code"].fillna("NONE")

    # 9. Build COMPLETE store-night spine (all night-enabled stores x all post-launch nights)
    night_stores = stores[stores["night_enabled"] == True][["store_id", "city"]].copy()
    post_dates = pd.date_range("2026-09-28", "2026-11-22", freq="D").strftime("%Y-%m-%d")
    spine = night_stores.assign(key=1).merge(
        pd.DataFrame({"order_date_ist": post_dates, "key": 1}), on="key"
    ).drop(columns=["key"])

    sn_orders = (
        delivered[(delivered["is_post_launch"] == 1) & (delivered["is_night"] == 1)]
        .groupby(["store_id", "order_date_ist"], as_index=False)
        .agg(night_orders_in_store_night=("order_id", "count"))
    )
    store_nights = spine.merge(sn_orders, on=["store_id", "order_date_ist"], how="left")
    store_nights["night_orders_in_store_night"] = store_nights["night_orders_in_store_night"].fillna(0).astype(int)
    store_nights["night_store_cost_inr"] = float(cost_sheet["night_store_cost_per_store_per_night_inr"])
    store_nights["cost_per_order_if_any"] = np.where(
        store_nights["night_orders_in_store_night"] > 0,
        store_nights["night_store_cost_inr"] / store_nights["night_orders_in_store_night"],
        np.nan,
    )
    dq["night_enabled_stores"] = int(len(night_stores))
    dq["post_launch_nights"] = int(len(post_dates))
    dq["total_store_nights"] = int(len(store_nights))
    dq["store_nights_with_orders"] = int((store_nights["night_orders_in_store_night"] > 0).sum())
    dq["zero_order_store_nights"] = int((store_nights["night_orders_in_store_night"] == 0).sum())
    dq["total_night_store_cost_inr"] = float(store_nights["night_store_cost_inr"].sum())

    # Attach allocated night store cost per order (0 for day or pre-launch)
    sn_alloc = store_nights[["store_id", "order_date_ist", "night_orders_in_store_night", "cost_per_order_if_any"]].copy()
    delivered = delivered.merge(sn_alloc, on=["store_id", "order_date_ist"], how="left")
    delivered["night_store_cost_alloc"] = np.where(
        (delivered["is_post_launch"] == 1) & (delivered["is_night"] == 1),
        delivered["cost_per_order_if_any"],
        0.0,
    )
    delivered = delivered.drop(columns=["cost_per_order_if_any"])

    # 10. Unit economics per order
    gm_rate = float(cost_sheet["gross_margin_on_goods"])
    pkg_cost = float(cost_sheet["packaging_cost_per_order"])

    delivered["packaging_cost"] = pkg_cost
    # Per cost_sheet.json: "Net revenue = 22% of (GMV - discount) + delivery fee."
    delivered["net_revenue"] = (gm_rate * (delivered["gmv"] - delivered["discount"]) + delivered["delivery_fee"]).round(4)
    delivered["contribution_margin"] = (
        delivered["net_revenue"]
        - delivered["rider_cost_per_order"]
        - delivered["packaging_cost"]
        - delivered["night_store_cost_alloc"]
    ).round(4)

    # Also compute refund-adjusted variants for sensitivity analysis & transparency
    # Variant B: gross margin applies only to unrefunded goods: 0.22 * (GMV - refund - discount) + delivery_fee
    delivered["net_revenue_ex_refund_margin"] = (
        gm_rate * (delivered["gmv"] - delivered["refund_amount"] - delivered["discount"]) + delivered["delivery_fee"]
    ).round(4)
    delivered["cm_ex_refund_margin"] = (
        delivered["net_revenue_ex_refund_margin"]
        - delivered["rider_cost_per_order"]
        - delivered["packaging_cost"]
        - delivered["night_store_cost_alloc"]
    ).round(4)
    # Variant C: platform absorbs 100% of refunded GMV: net_revenue - refund_amount - costs
    delivered["cm_full_refund_loss"] = (
        delivered["contribution_margin"] - delivered["refund_amount"]
    ).round(4)

    # Check non-night store night orders
    dq["night_orders_from_non_night_store"] = int(
        ((delivered["is_night"] == 1) & (delivered["night_enabled"] == False)).sum()
    )
    dq["pre_launch_night_orders"] = int(
        ((delivered["is_post_launch"] == 0) & (delivered["is_night"] == 1)).sum()
    )

    # Check exact sum of allocated night store cost == total store-night cost (when no zero-order store-nights)
    alloc_sum = float(delivered.loc[(delivered["is_post_launch"] == 1) & (delivered["is_night"] == 1), "night_store_cost_alloc"].sum())
    dq["allocated_night_store_cost_sum"] = round(alloc_sum, 2)
    assert abs(alloc_sum - dq["total_night_store_cost_inr"]) < 1.0 or dq["zero_order_store_nights"] > 0

    # Save cleaned outputs
    cols_drop = ["ts_ist", "refund_order_id"]
    delivered_out = delivered.drop(columns=[c for c in cols_drop if c in delivered.columns]).copy()
    delivered_out.to_csv(CLEAN_DIR / "orders_delivered_cleaned.csv", index=False)

    # Save compact parquet if pyarrow available
    try:
        delivered_out.to_parquet(CLEAN_DIR / "orders_delivered_cleaned.parquet", index=False)
    except Exception:
        pass

    refunds_out = refunds.drop(columns=["ts_ist"]).merge(
        delivered[["order_id", "order_ts_ist", "order_date_ist", "order_hour_ist", "is_night", "day_night", "is_post_launch", "period", "week_num", "city", "gmv", "experiment_group"]]
        .rename(columns={
            "order_id": "base_order_id",
            "order_ts_ist": "parent_order_ts_ist",
            "order_date_ist": "parent_order_date_ist",
            "order_hour_ist": "parent_order_hour_ist",
            "is_night": "parent_is_night",
            "day_night": "parent_day_night",
            "is_post_launch": "parent_is_post_launch",
            "period": "parent_period",
            "week_num": "parent_week_num",
            "city": "parent_city",
            "gmv": "parent_gmv",
            "experiment_group": "parent_experiment_group",
        }),
        on="base_order_id",
        how="left",
    )
    refunds_out.to_csv(CLEAN_DIR / "refunds_cleaned.csv", index=False)
    store_nights.to_csv(CLEAN_DIR / "store_nights.csv", index=False)
    customers.to_csv(CLEAN_DIR / "customers_cleaned.csv", index=False)
    stores.to_csv(CLEAN_DIR / "stores_cleaned.csv", index=False)
    riders.to_csv(CLEAN_DIR / "riders_cleaned.csv", index=False)
    exp.to_csv(CLEAN_DIR / "experiment_assignment_cleaned.csv", index=False)
    rider_cost.to_csv(CLEAN_DIR / "cost_rider_by_hour.csv", index=False)

    with open(OUT_DIR / "data_quality_summary.json", "w") as f:
        json.dump(dq, f, indent=2)

    print("=== DATA CLEANING COMPLETE ===")
    print(json.dumps(dq, indent=2))


if __name__ == "__main__":
    run_cleaning()
