import json
from pathlib import Path
import pandas as pd
import numpy as np

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

def main():
    orders = pd.read_csv(RAW_DIR / "orders.csv", dtype={"order_id": str, "customer_id": str, "store_id": str, "rider_id": str, "city": str, "created_at": str, "source_system": str, "status": str, "promo_code": str})
    customers = pd.read_csv(RAW_DIR / "customers.csv", dtype=str)
    stores = pd.read_csv(RAW_DIR / "stores.csv", dtype={"store_id": str, "city": str})
    riders = pd.read_csv(RAW_DIR / "riders.csv", dtype=str)
    exp = pd.read_csv(RAW_DIR / "experiment_assignment.csv", dtype=str)
    rider_cost = pd.read_csv(RAW_DIR / "cost_rider_by_hour.csv")
    with open(RAW_DIR / "cost_sheet.json") as f:
        cost_sheet = json.load(f)

    print("=== SHAPES ===")
    for name, df in [("orders", orders), ("customers", customers), ("stores", stores), ("riders", riders), ("experiment_assignment", exp), ("cost_rider_by_hour", rider_cost)]:
        print(f"{name}: {df.shape}")

    print("\n=== COST SHEET ===")
    print(json.dumps(cost_sheet, indent=2))

    print("\n=== ORDERS DTYPES & NULLS ===")
    print(orders.dtypes)
    print("\nNull counts:")
    print(orders.isna().sum())

    print("\n=== ORDERS STATUS ===")
    print(orders["status"].value_counts(dropna=False))

    print("\n=== ORDERS IS_TEST ===")
    print(orders["is_test"].value_counts(dropna=False))

    print("\n=== ORDERS SOURCE_SYSTEM ===")
    print(orders["source_system"].value_counts(dropna=False))

    print("\n=== ORDERS CITY RAW VALUES ===")
    print(orders["city"].value_counts(dropna=False))

    print("\n=== ORDERS PROMO_CODE ===")
    print(orders["promo_code"].value_counts(dropna=False))

    print("\n=== ORDERS EXACT DUPLICATES ===")
    print("Full-row exact duplicates:", orders.duplicated().sum())
    print("Subset [order_id, status] duplicates:", orders.duplicated(subset=["order_id", "status"]).sum())
    print("Subset [order_id] duplicates:", orders.duplicated(subset=["order_id"]).sum())

    # Check timestamps ending with Z vs not ending with Z vs source_system
    ends_z = orders["created_at"].fillna("").str.endswith("Z")
    has_t = orders["created_at"].fillna("").str.contains("T")
    has_offset = orders["created_at"].fillna("").str.contains(r"\+\d{2}:\d{2}|-\d{2}:\d{2}$", regex=True)
    print("\n=== TIMESTAMP FORMATS ===")
    print(pd.crosstab(orders["source_system"].fillna("NULL"), [ends_z.rename("ends_Z"), has_t.rename("has_T"), has_offset.rename("has_offset")]))

    # Check any weird timestamp strings
    print("\nSample timestamps by source_system:")
    for s in orders["source_system"].dropna().unique():
        print(f"  {s}: {orders.loc[orders['source_system'] == s, 'created_at'].head(5).tolist()}")
    pat1 = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$"
    pat2 = r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$"
    matches_pat = orders["created_at"].fillna("").str.match(pat1) | orders["created_at"].fillna("").str.match(pat2)
    print("Non-matching timestamp strings:", (~matches_pat).sum())
    if (~matches_pat).sum() > 0:
        print(orders.loc[~matches_pat, ["order_id", "source_system", "created_at", "status"]].head(20))

    # Inspect duplicates detail
    print("\n=== DUPLICATE ORDER_ID ANALYSIS ===")
    dup_id_status = orders[orders.duplicated(subset=["order_id", "status"], keep=False)].sort_values(["order_id", "status"])
    print("Rows involved in (order_id, status) dups:", len(dup_id_status))
    print("Status breakdown of (order_id, status) dups:")
    print(dup_id_status["status"].value_counts(dropna=False))
    # Are those exact duplicates across ALL columns or do some columns differ?
    grp = dup_id_status.groupby(["order_id", "status"]).nunique(dropna=False)
    diff_cols = (grp > 1).sum()
    print("Columns that differ within (order_id, status) duplicate groups:")
    print(diff_cols[diff_cols > 0])
    if (grp > 1).any().any():
        sample_keys = grp[(grp > 1).any(axis=1)].head(5).index.tolist()
        for oid, st in sample_keys:
            print(f"\nSample differing dup ({oid}, {st}):")
            print(orders[(orders["order_id"] == oid) & (orders["status"] == st)])

    # Check non-exact full dup breakdown by status & is_test & source_system
    full_dup_mask = orders.duplicated(keep="first")
    print("\nFull-row dup breakdown by status:")
    print(orders.loc[full_dup_mask, "status"].value_counts(dropna=False))
    print("Full-row dup breakdown by is_test:")
    print(orders.loc[full_dup_mask, "is_test"].value_counts(dropna=False))
    print("Full-row dup breakdown by source_system:")
    print(orders.loc[full_dup_mask, "source_system"].value_counts(dropna=False))

    # Check duplicate (order_id, status) with different is_test or delivered vs refunded
    print("\n=== REFUND ROWS INSPECTION ===")
    refs = orders[orders["status"] == "REFUNDED"]
    print("Total REFUNDED rows:", len(refs))
    print(refs[["order_id", "status", "gmv", "discount", "delivery_fee", "promised_minutes", "delivered_minutes", "is_test", "source_system"]].head(10))
    print("REFUNDED gmv summary:\n", refs["gmv"].describe())
    print("REFUNDED discount summary:\n", refs["discount"].describe())
    print("REFUNDED delivery_fee summary:\n", refs["delivery_fee"].describe())
    print("REFUNDED is_test counts:\n", refs["is_test"].value_counts(dropna=False))
    print("REFUNDED promo_code counts:\n", refs["promo_code"].value_counts(dropna=False))

    # Check DELIVERED rows numeric summaries
    dels = orders[orders["status"] == "DELIVERED"]
    print("\n=== DELIVERED ROWS SUMMARY ===")
    print(dels[["gmv", "discount", "delivery_fee", "promised_minutes", "delivered_minutes"]].describe())
    print("DELIVERED negative gmv:", (dels["gmv"] <= 0).sum())
    print("DELIVERED negative discount:", (dels["discount"] < 0).sum())
    print("DELIVERED negative delivery_fee:", (dels["delivery_fee"] < 0).sum())
    print("DELIVERED discount > gmv:", (dels["discount"] > dels["gmv"]).sum())
    print("DELIVERED promised_minutes values:\n", dels["promised_minutes"].value_counts(dropna=False).sort_index())
    print("DELIVERED delivered_minutes min/max:", dels["delivered_minutes"].min(), dels["delivered_minutes"].max())

    # Check other statuses
    other = orders[~orders["status"].isin(["DELIVERED", "REFUNDED"])]
    print("\n=== OTHER STATUSES ===")
    print(len(other))
    if len(other) > 0:
        print(other.head(10))

    # Check is_test == True rows
    tests = orders[orders["is_test"] == True]
    print("\n=== TEST ORDERS ===")
    print("Total is_test == True:", len(tests))
    print(tests["status"].value_counts(dropna=False))
    print("Unique order_ids in test:", tests["order_id"].nunique())
    print("Test customer_ids sample:", tests["customer_id"].value_counts().head(10))

    # Check any suspicious customer_id/store_id/rider_id even if is_test == False
    print("\n=== REFERENTIAL INTEGRITY ===")
    print("Orders customer_id not in customers:", (~orders["customer_id"].isin(customers["customer_id"])).sum())
    print("Orders store_id not in stores:", (~orders["store_id"].isin(stores["store_id"])).sum())
    print("Orders rider_id not in riders:", (~orders["rider_id"].isin(riders["rider_id"])).sum())
    print("Orders rider_id is null:", orders["rider_id"].isna().sum())
    print("Customers unique:", customers["customer_id"].nunique(), "rows:", len(customers))
    print("Customers city values:", customers["city"].value_counts(dropna=False).to_dict())
    print("Customers nulls:", customers.isna().sum().to_dict())
    print("Customers signup_date range:", customers["signup_date"].min(), "to", customers["signup_date"].max())
    print("Stores unique:", stores["store_id"].nunique(), "rows:", len(stores))
    print("Riders unique:", riders["rider_id"].nunique(), "rows:", len(riders))
    print("Riders city values:", riders["city"].value_counts(dropna=False).to_dict())
    print("Exp unique:", exp["customer_id"].nunique(), "rows:", len(exp))
    print("Exp groups:", exp["experiment_group"].value_counts(dropna=False).to_dict())
    print("Exp assigned_at:", exp["assigned_at"].value_counts(dropna=False).to_dict())
    print("Exp customer_id not in customers:", (~exp["customer_id"].isin(customers["customer_id"])).sum())
    print("Customers not in exp:", (~customers["customer_id"].isin(exp["customer_id"])).sum())

    # Check city mismatch between order city (normalized), customer city, store city, rider city
    city_map = {
        "bengaluru": "Bengaluru", "bangalore": "Bengaluru", "blr": "Bengaluru",
        "mumbai": "Mumbai", "bombay": "Mumbai", "mum": "Mumbai",
        "gurugram": "Gurugram", "gurgaon": "Gurugram", "ggn": "Gurugram",
        "hyderabad": "Hyderabad", "hyd": "Hyderabad"
    }
    o_norm = orders["city"].astype(str).str.strip().str.lower().map(city_map).fillna("UNMAPPED:" + orders["city"].astype(str))
    print("\n=== NORMALIZED ORDER CITY ===")
    print(o_norm.value_counts(dropna=False))

    m = orders[["order_id", "customer_id", "store_id", "rider_id", "status", "is_test"]].copy()
    m["o_city"] = o_norm
    m = m.merge(customers[["customer_id", "city"]].rename(columns={"city": "c_city"}), on="customer_id", how="left")
    m = m.merge(stores[["store_id", "city"]].rename(columns={"city": "s_city"}), on="store_id", how="left")
    m = m.merge(riders[["rider_id", "city"]].rename(columns={"city": "r_city"}), on="rider_id", how="left")
    print("\nCity mismatches (order vs store):", (m["o_city"] != m["s_city"]).sum())
    print("City mismatches (order vs customer):", (m["o_city"] != m["c_city"]).sum())
    print("City mismatches (order vs rider):", (m["o_city"] != m["r_city"]).sum())
    print("City mismatches (store vs customer):", (m["s_city"] != m["c_city"]).sum())
    print("City mismatches (store vs rider):", (m["s_city"] != m["r_city"]).sum())

    # Check refund linkage to delivered orders
    del_ids = set(orders.loc[orders["status"] == "DELIVERED", "order_id"])
    ref_ids = set(orders.loc[orders["status"] == "REFUNDED", "order_id"])
    print("\n=== REFUND LINKAGE ===")
    print("Unique DELIVERED order_ids:", len(del_ids))
    print("Unique REFUNDED order_ids:", len(ref_ids))
    print("REFUNDED order_ids NOT in DELIVERED:", len(ref_ids - del_ids))
    print("Orders with >1 REFUNDED row (before dedup):", (orders[orders["status"]=="REFUNDED"]["order_id"].value_counts() > 1).sum())

    # Check timestamps and test overlap
    print("\n=== REFUND vs DELIVERED VALUE COMPARISON ===")
    d_nodup = orders[orders["status"]=="DELIVERED"].drop_duplicates(subset=["order_id"])
    r_nodup = orders[orders["status"]=="REFUNDED"].drop_duplicates(subset=["order_id"])
    dr = r_nodup.merge(d_nodup, on="order_id", suffixes=("_ref", "_del"))
    print("Merged refund-delivered pairs:", len(dr))
    print("Full refund (abs(gmv_ref) == gmv_del):", (np.isclose(dr["gmv_ref"].abs(), dr["gmv_del"], atol=0.02)).sum())
    print("Partial refund:", (~np.isclose(dr["gmv_ref"].abs(), dr["gmv_del"], atol=0.02)).sum())
    ratio = dr["gmv_ref"].abs() / dr["gmv_del"]
    print("Refund GMV ratio summary:\n", ratio.describe())
    print("Refund created_at == delivered created_at:", (dr["created_at_ref"] == dr["created_at_del"]).sum())
    print("Refund discount != 0:", (dr["discount_ref"] != 0).sum())
    print("Refund delivery_fee != 0:", (dr["delivery_fee_ref"] != 0).sum())
    print("Refund is_test != del is_test:", (dr["is_test_ref"] != dr["is_test_del"]).sum())
    print("Sample refund ratios if partial:")
    if (~np.isclose(dr["gmv_ref"].abs(), dr["gmv_del"], atol=0.02)).sum() > 0:
        print(dr.loc[~np.isclose(dr["gmv_ref"].abs(), dr["gmv_del"], atol=0.02), ["order_id","gmv_del","gmv_ref","discount_del","discount_ref","delivery_fee_del","delivery_fee_ref","created_at_del","created_at_ref"]].head(10))

    # Check if any delivered/refunded orders are from non-night-enabled stores during night!
    # First parse timestamps properly
    def to_ist(df):
        dt = pd.to_datetime(df["created_at"], errors="coerce", utc=False)
        return dt

    ts_raw = orders["created_at"].copy()
    is_utc = orders["source_system"] == "legacy_pos"
    # parse separately
    dt_utc = pd.to_datetime(ts_raw[is_utc], errors="coerce", utc=True).dt.tz_convert("Asia/Kolkata")
    dt_ist = pd.to_datetime(ts_raw[~is_utc], errors="coerce").dt.tz_localize("Asia/Kolkata")
    dt_all = pd.concat([dt_utc, dt_ist]).reindex(orders.index)
    print("\n=== TIMESTAMP PARSING ===")
    print("Null parsed timestamps:", dt_all.isna().sum())
    print("Min IST:", dt_all.min())
    print("Max IST:", dt_all.max())
    print("Min UTC source raw:", ts_raw[is_utc].min(), "Max:", ts_raw[is_utc].max())
    print("Min IST source raw:", ts_raw[~is_utc].min(), "Max:", ts_raw[~is_utc].max())

    # Check if legacy_pos timestamps always end in Z and app timestamps never end in Z
    print("\nlegacy_pos rows count:", is_utc.sum())
    print("ends_Z rows count:", ends_z.sum())
    print("legacy_pos but not ends_Z:", (is_utc & ~ends_z).sum())
    print("not legacy_pos but ends_Z:", (~is_utc & ends_z).sum())

    # Check non-night-enabled store night orders
    o_chk = orders.copy()
    o_chk["ts_ist"] = dt_all
    o_chk["hour_ist"] = o_chk["ts_ist"].dt.hour
    o_chk = o_chk.merge(stores[["store_id", "night_enabled"]], on="store_id", how="left")
    print("\n=== NIGHT ORDERS BY NIGHT_ENABLED (raw delivered, non-test) ===")
    d_nt = o_chk[(o_chk["status"] == "DELIVERED") & (o_chk["is_test"] == False)].drop_duplicates(subset=["order_id"])
    print(pd.crosstab(d_nt["hour_ist"].between(0, 3), d_nt["night_enabled"]))
    print("\n=== HOUR DISTRIBUTION (since launch, dedup, non-test delivered) ===")
    launch_ts = pd.Timestamp("2026-09-28 00:00:00", tz="Asia/Kolkata")
    print(d_nt.loc[d_nt["ts_ist"] >= launch_ts, "hour_ist"].value_counts().sort_index())
    print("\n=== HOUR DISTRIBUTION (pre-launch, dedup, non-test delivered) ===")
    print(d_nt.loc[d_nt["ts_ist"] < launch_ts, "hour_ist"].value_counts().sort_index())

    # Check promo codes vs experiment group & night/day
    print("\n=== PROMO CODES vs PERIOD & DELIVERY FEE ===")
    d_nt["is_post"] = d_nt["ts_ist"] >= launch_ts
    d_nt["is_night"] = d_nt["hour_ist"].between(0, 3)
    print(d_nt.groupby(["is_post", "is_night", "promo_code"], dropna=False).agg(
        orders=("order_id", "count"),
        avg_discount=("discount", "mean"),
        avg_del_fee=("delivery_fee", "mean"),
        avg_gmv=("gmv", "mean"),
        avg_promised=("promised_minutes", "mean"),
        avg_delivered=("delivered_minutes", "mean"),
    ))

    # Check test orders details
    print("\n=== TEST ORDER IDS & CHARACTERISTICS ===")
    if len(tests) > 0:
        print(tests[["order_id", "customer_id", "store_id", "city", "created_at", "status", "gmv", "is_test"]].head(10))
    # Check for suspiciously named order_ids or customer_ids in non-test
    susp_c = d_nt["customer_id"].str.contains("test|TEST|demo|DEMO", regex=True).sum()
    susp_o = d_nt["order_id"].str.contains("test|TEST|demo|DEMO", regex=True).sum()
    print("Non-test rows with suspicious customer_id:", susp_c, "order_id:", susp_o)
    print("Non-test rows with gmv == 0 or gmv > 10000:", ((d_nt["gmv"] <= 0) | (d_nt["gmv"] > 10000)).sum())
    print("Unique order_ids with non-standard pattern:", (~d_nt["order_id"].str.match(r"^O\d{7}$")).sum())
    if (~d_nt["order_id"].str.match(r"^O\d{7}$")).sum() > 0:
        print(d_nt.loc[~d_nt["order_id"].str.match(r"^O\d{7}$"), ["order_id","customer_id","gmv","status","is_test"]].head(10))

    # Check non-delivered test orders and raw rows matching any test pattern
    print("Raw order_ids not matching ^O\\d{7}$:", (~orders["order_id"].str.match(r"^O\d{7}$")).sum())
    if (~orders["order_id"].str.match(r"^O\d{7}$")).sum() > 0:
        print(orders.loc[~orders["order_id"].str.match(r"^O\d{7}$"), ["order_id","customer_id","gmv","status","is_test"]].value_counts().head(10))

    # Check store-nights date range
    post_dates = d_nt.loc[d_nt["is_post"], "ts_ist"].dt.date
    print("\n=== DATE RANGE ===")
    print("Pre-launch:", d_nt.loc[~d_nt["is_post"], "ts_ist"].dt.date.min(), "to", d_nt.loc[~d_nt["is_post"], "ts_ist"].dt.date.max(),
          "unique days:", d_nt.loc[~d_nt["is_post"], "ts_ist"].dt.date.nunique())
    print("Post-launch:", post_dates.min(), "to", post_dates.max(),
          "unique days:", post_dates.nunique())
    print("Night orders post-launch unique dates:", d_nt.loc[d_nt["is_post"] & d_nt["is_night"], "ts_ist"].dt.date.nunique())
    print("Night-enabled stores:", stores["night_enabled"].sum())
    print("Expected store-nights (16 stores * 56 nights):", int(stores["night_enabled"].sum()) * 56)
    actual_sn = d_nt.loc[d_nt["is_post"] & d_nt["is_night"]].groupby(["store_id", d_nt["ts_ist"].dt.date]).size()
    print("Actual store-nights with >=1 order:", len(actual_sn))
    print("Zero-order store-nights:", int(stores["night_enabled"].sum()) * 56 - len(actual_sn))

    # Check raw UTC rows that shift across midnight (day <-> night) when converted to IST!
    naive_utc_hr = pd.to_datetime(orders.loc[is_utc, "created_at"], errors="coerce").dt.hour
    ist_hr = dt_all.loc[is_utc].dt.hour
    utc_naive_night = naive_utc_hr.between(0, 3)
    ist_actual_night = ist_hr.between(0, 3)
    print("\n=== UTC->IST NIGHT/DAY RECLASSIFICATION (all raw UTC rows) ===")
    print(pd.crosstab(utc_naive_night.rename("naive_UTC_night"), ist_actual_night.rename("actual_IST_night")))
    # Same for dedup non-test delivered post-launch
    utc_post = d_nt[d_nt["source_system"] == "legacy_pos"].copy()
    utc_post = utc_post[utc_post["is_post"]]
    naive_hr_p = pd.to_datetime(utc_post["created_at"]).dt.hour
    print("Post-launch dedup non-test delivered UTC rows reclassified:")
    print(pd.crosstab(naive_hr_p.between(0, 3).rename("naive_UTC_night"), utc_post["is_night"].rename("actual_IST_night")))

if __name__ == "__main__":
    main()
