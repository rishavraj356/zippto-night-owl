from pathlib import Path
import pandas as pd
import numpy as np

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
orders = pd.read_csv(RAW_DIR / "orders.csv", dtype={"order_id": str, "customer_id": str, "store_id": str, "rider_id": str, "city": str, "created_at": str, "source_system": str, "status": str, "promo_code": str})
customers = pd.read_csv(RAW_DIR / "customers.csv", dtype=str)
stores = pd.read_csv(RAW_DIR / "stores.csv", dtype={"store_id": str, "city": str})
riders = pd.read_csv(RAW_DIR / "riders.csv", dtype=str)
exp = pd.read_csv(RAW_DIR / "experiment_assignment.csv", dtype=str)

# 1. Inspect duplicate (order_id, status) rows in full detail
dup_mask = orders.duplicated(subset=["order_id", "status"], keep=False)
dups = orders[dup_mask].sort_values(["order_id", "status"]).copy()
print("=== DUPLICATE COUNTS BY GROUP SIZE ===")
print(dups.groupby(["order_id", "status"]).size().value_counts())

print("\n=== SAMPLE DIFFERING DUPLICATES (FULL COLS) ===")
grp = dups.groupby(["order_id", "status"]).nunique(dropna=False)
diff_keys = grp[(grp > 1).any(axis=1)].index
for oid, st in list(diff_keys[:5]):
    print(f"\n--- ({oid}, {st}) ---")
    print(dups[(dups["order_id"] == oid) & (dups["status"] == st)][["order_id","city","created_at","source_system","status","gmv","is_test"]].to_string())

# Verify if after normalizing city + converting created_at to IST, ALL (order_id, status) duplicates are identical on all substantive columns!
city_map = {
    "bengaluru": "Bengaluru", "bangalore": "Bengaluru", "blr": "Bengaluru",
    "mumbai": "Mumbai", "bombay": "Mumbai", "mum": "Mumbai",
    "gurugram": "Gurugram", "gurgaon": "Gurugram", "ggn": "Gurugram",
    "hyderabad": "Hyderabad", "hyd": "Hyderabad"
}
orders["city_norm"] = orders["city"].str.strip().str.lower().map(city_map)
is_utc = orders["source_system"] == "legacy_pos"
dt_utc = pd.to_datetime(orders.loc[is_utc, "created_at"], utc=True).dt.tz_convert("Asia/Kolkata")
dt_ist = pd.to_datetime(orders.loc[~is_utc, "created_at"]).dt.tz_localize("Asia/Kolkata")
orders["ts_ist"] = pd.concat([dt_utc, dt_ist]).reindex(orders.index)

print("\n=== AFTER NORMALIZING CITY + IST: DO DUPLICATES DIFFER ON ANY COLUMN (excl raw city/created_at/source_system)? ===")
sub_cols = ["order_id","customer_id","store_id","rider_id","city_norm","ts_ist","status","gmv","discount","delivery_fee","promo_code","promised_minutes","delivered_minutes","is_test"]
dups_norm = orders[orders.duplicated(subset=["order_id"], keep=False)].sort_values("order_id")
grp_norm = dups_norm.groupby("order_id")[sub_cols].nunique(dropna=False)
print((grp_norm > 1).sum())

# Breakdown of duplicate rows (extra rows beyond first occurrence per order_id)
print("\n=== BREAKDOWN OF 3,702 EXTRA DUPLICATE ROWS ===")
extra = orders[orders.duplicated(subset=["order_id"], keep="first")]
print("Total extra rows (all statuses, incl test):", len(extra))
print("By status:\n", extra["status"].value_counts())
print("By is_test:\n", extra["is_test"].value_counts())
print("By (status, is_test):\n", pd.crosstab(extra["status"], extra["is_test"]))
print("By source_system:\n", extra["source_system"].value_counts())

# Also check if we deduplicate BEFORE vs AFTER removing is_test
print("\nUnique duplicate order_ids:", orders.loc[orders.duplicated(subset=["order_id"], keep=False), "order_id"].nunique())
print("Non-test extra dup rows:", len(orders[~orders["is_test"]][orders[~orders["is_test"]].duplicated(subset=["order_id"], keep="first")]))
print("Test extra dup rows:", len(orders[orders["is_test"]][orders[orders["is_test"]].duplicated(subset=["order_id"], keep="first")]))

# 2. Check UTC rows breakdown carefully!
print("\n=== UTC ROWS BREAKDOWN (for Q11) ===")
print("Raw rows with source_system == 'legacy_pos':", (orders["source_system"] == "legacy_pos").sum())
print("Raw rows ending in 'Z':", orders["created_at"].str.endswith("Z").sum())
print("By status (raw):\n", orders.loc[is_utc, "status"].value_counts())
print("By is_test (raw):\n", orders.loc[is_utc, "is_test"].value_counts())
print("After dedup (all rows):", orders.drop_duplicates(subset=["order_id"]).loc[lambda d: d["source_system"]=="legacy_pos"].shape[0])

# Check if raw dup has mixed app/legacy_pos — wait: if one row is app and one is legacy_pos, which row is kept?
# Note both convert to exact same ts_ist!
dup_mixed_src = dups_norm.groupby("order_id")["source_system"].nunique()
print("Dup groups with mixed source_system (app + legacy_pos):", (dup_mixed_src > 1).sum())
print("Dup groups with both app:", (dups_norm.groupby("order_id")["source_system"].apply(lambda s: (s=="app").all())).sum())
print("Dup groups with both legacy_pos:", (dups_norm.groupby("order_id")["source_system"].apply(lambda s: (s=="legacy_pos").all())).sum())

# 3. Check timestamps beyond 2026-11-22
print("\n=== TIMESTAMPS ON 2026-11-23 ===")
print(orders[orders["ts_ist"].dt.date > pd.Timestamp("2026-11-22").date()][["order_id","status","created_at","source_system","ts_ist","gmv"]].head(15).to_string())
print("Count by status on 2026-11-23:\n", orders[orders["ts_ist"].dt.date > pd.Timestamp("2026-11-22").date()]["status"].value_counts())

# 4. Check REFUNDED linkage via base order_id (strip -R)
refs = orders[orders["status"] == "REFUNDED"].drop_duplicates(subset=["order_id"]).copy()
refs["base_order_id"] = refs["order_id"].str.replace(r"-R$", "", regex=True)
dels = orders[orders["status"] == "DELIVERED"].drop_duplicates(subset=["order_id"]).copy()
print("\n=== REFUND LINKAGE (stripping -R) ===")
print("Unique REFUNDED rows:", len(refs))
print("Unique base_order_ids in REFUNDED:", refs["base_order_id"].nunique())
print("base_order_ids in DELIVERED:", refs["base_order_id"].isin(dels["order_id"]).sum())
print("base_order_ids NOT in DELIVERED:", (~refs["base_order_id"].isin(dels["order_id"])).sum())
dr = refs.merge(dels, left_on="base_order_id", right_on="order_id", suffixes=("_ref", "_del"))
print("Matched pairs:", len(dr))
print("Full refund (abs gmv_ref == gmv_del):", np.isclose(dr["gmv_ref"].abs(), dr["gmv_del"], atol=0.02).sum())
print("Partial refund:", (~np.isclose(dr["gmv_ref"].abs(), dr["gmv_del"], atol=0.02)).sum())
ratio = dr["gmv_ref"].abs() / dr["gmv_del"]
print("Ratio describe:\n", ratio.describe())
print("Time diff (ref - del) in minutes describe:\n", ((dr["ts_ist_ref"] - dr["ts_ist_del"]).dt.total_seconds()/60).describe())
print("Any refund where is_test_ref != is_test_del:", (dr["is_test_ref"] != dr["is_test_del"]).sum())
print("Any refund where store_id_ref != store_id_del:", (dr["store_id_ref"] != dr["store_id_del"]).sum())
print("Any refund where customer_id_ref != customer_id_del:", (dr["customer_id_ref"] != dr["customer_id_del"]).sum())
print("Refund discount value counts:\n", dr["discount_ref"].value_counts().head(10))
print("Refund delivery_fee value counts:\n", dr["delivery_fee_ref"].value_counts().head(10))
print("Refund with night/day flip (ref vs del):", (((dr["ts_ist_ref"].dt.hour.between(0,3)) != (dr["ts_ist_del"].dt.hour.between(0,3)))).sum())
print("Refund where del is pre-launch and ref is post-launch:", ((dr["ts_ist_del"] < pd.Timestamp("2026-09-28 00:00:00", tz="Asia/Kolkata")) & (dr["ts_ist_ref"] >= pd.Timestamp("2026-09-28 00:00:00", tz="Asia/Kolkata"))).sum())

# 5. Check city mismatches across orders, customers, stores, riders
print("\n=== REFERENTIAL & CITY INTEGRITY ===")
m = orders.drop_duplicates(subset=["order_id"]).copy()
m = m.merge(customers[["customer_id","city"]].rename(columns={"city":"c_city"}), on="customer_id", how="left")
m = m.merge(stores[["store_id","city","night_enabled"]].rename(columns={"city":"s_city"}), on="store_id", how="left")
m = m.merge(riders[["rider_id","city"]].rename(columns={"city":"r_city"}), on="rider_id", how="left")
print("Missing customer (non-test):", m.loc[~m["is_test"], "c_city"].isna().sum())
print("Missing customer (test):", m.loc[m["is_test"], "c_city"].isna().sum())
print("Missing store (all):", m["s_city"].isna().sum())
print("Missing rider (all):", m["r_city"].isna().sum())
print("Order city != Store city (non-test):", (m.loc[~m["is_test"], "city_norm"] != m.loc[~m["is_test"], "s_city"]).sum())
print("Order city != Customer city (non-test):", (m.loc[~m["is_test"], "city_norm"] != m.loc[~m["is_test"], "c_city"]).sum())
print("Order city != Rider city (non-test):", (m.loc[~m["is_test"], "city_norm"] != m.loc[~m["is_test"], "r_city"]).sum())
print("Order city != Store city (test):", (m.loc[m["is_test"], "city_norm"] != m.loc[m["is_test"], "s_city"]).sum())

# 6. Check duplicate exact vs fuzzy test orders
print("\n=== TEST ORDERS DETAIL ===")
print("Raw test rows:", orders["is_test"].sum())
print("Unique test order_ids:", orders.loc[orders["is_test"], "order_id"].nunique())
print("Test orders customer_ids:", orders.loc[orders["is_test"], "customer_id"].value_counts())
print("Test orders gmv value counts:", orders.loc[orders["is_test"], "gmv"].value_counts())
print("Test orders status counts (raw):", orders.loc[orders["is_test"], "status"].value_counts())
print("Test orders status counts (dedup):", m.loc[m["is_test"], "status"].value_counts())
print("Raw orders with customer_id not in customers:", (~orders["customer_id"].isin(customers["customer_id"])).sum())
print("Raw orders with non-test and customer_id not in customers:", (~orders.loc[~orders["is_test"], "customer_id"].isin(customers["customer_id"])).sum())

# 7. Check store-nights with few orders!
d_nt = m[(m["status"] == "DELIVERED") & (~m["is_test"]) & (m["ts_ist"] >= pd.Timestamp("2026-09-28 00:00:00", tz="Asia/Kolkata"))].copy()
d_nt["is_night"] = d_nt["ts_ist"].dt.hour.between(0, 3)
d_nt["date_ist"] = d_nt["ts_ist"].dt.date
sn = d_nt[d_nt["is_night"]].groupby(["city_norm", "store_id", "date_ist"]).size().reset_index(name="orders")
print("\n=== STORE-NIGHT ORDER COUNTS ===")
print(sn.groupby("city_norm")["orders"].describe())
print("Total store-nights with orders:", len(sn), "out of 16*56=896")
print("Min orders in any store-night:", sn["orders"].min())

# 8. Check night orders with delivery_fee vs experiment_group
print("\n=== NIGHT ORDERS: DELIVERY FEE BY EXPERIMENT GROUP ===")
dn = d_nt[d_nt["is_night"]].merge(exp, on="customer_id", how="left")
print(dn.groupby(["experiment_group", "delivery_fee"], dropna=False).size())
print("\nDay orders post-launch delivery_fee by experiment_group:")
dd = d_nt[~d_nt["is_night"]].merge(exp, on="customer_id", how="left")
print(dd.groupby(["experiment_group", "delivery_fee"], dropna=False).size())

# 9. Check pre-launch night orders (should be 0) and non-night store night orders (should be 0)
pre = m[(m["status"] == "DELIVERED") & (~m["is_test"]) & (m["ts_ist"] < pd.Timestamp("2026-09-28 00:00:00", tz="Asia/Kolkata"))]
print("\nPre-launch night orders (00-04 IST):", pre["ts_ist"].dt.hour.between(0,3).sum())
print("Post-launch CANCELLED rows:", m[(m["status"]=="CANCELLED") & (~m["is_test"]) & (m["ts_ist"] >= pd.Timestamp("2026-09-28 00:00:00", tz="Asia/Kolkata"))].shape[0])
print("All CANCELLED non-test rows:", m[(m["status"]=="CANCELLED") & (~m["is_test"])].shape[0])
print("All CANCELLED delivered_minutes non-null:", m.loc[m["status"]=="CANCELLED", "delivered_minutes"].notna().sum())
print("All DELIVERED delivered_minutes null:", m.loc[m["status"]=="DELIVERED", "delivered_minutes"].isna().sum())
print("All REFUNDED delivered_minutes non-null:", m.loc[m["status"]=="REFUNDED", "delivered_minutes"].notna().sum())
print("All DELIVERED delivered_minutes <= 0:", (m.loc[m["status"]=="DELIVERED", "delivered_minutes"] <= 0).sum())
print("All DELIVERED delivered_minutes > 60:", (m.loc[m["status"]=="DELIVERED", "delivered_minutes"] > 60).sum())
print("DELIVERED on-time check (delivered_minutes <= promised_minutes) nulls:", m.loc[m["status"]=="DELIVERED", ["delivered_minutes","promised_minutes"]].isna().sum().to_dict())

# 10. Check uncleaned city spellings detail
print("\n=== EXACT RAW CITY STRINGS (with repr for whitespace!) ===")
for val, cnt in orders["city"].value_counts(dropna=False).items():
    print(f"  {repr(val)}: {cnt}")
