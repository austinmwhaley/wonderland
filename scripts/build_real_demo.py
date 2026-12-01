#!/usr/bin/env python3
"""Build a real-stream demo from the 120k-customer store (the honest path to prove value).

The certified surface is the synthetic demo_v2 (5k customers). The 15 GB store in
`data/duckdb/` is a larger, realistic simulated store — 120k customers, 12.4M events, 2.98M
orders, 12 periods of randomized contact arms and holdouts, $112M gross margin — produced by
the repo's own generator. This builder samples a bounded, seeded subset of it and writes the
SAME layout the certification producers expect, so the task suite and the gates run on it
unchanged:

    <out>/path_b/path_b_customer_event_stream.parquet   (6-column canonical stream, ts <= as_of)
    <out>/path_a/{customer_features,customer_labels,path_a_wide_table}.parquet
    <out>/reference_truth.json
    <out>/manifest.json

The sample is deterministic: `hash(customer_key) % 1e6 < threshold`, the same rule the
encoder's reader uses, with threshold = 3 * --customers / population.

    python3 scripts/build_real_demo.py --out looking_glass/artifacts/customer_v1 --customers 2000
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

STORE = ROOT / "data" / "duckdb" / "customer_event_stream.parquet"
AS_OF = datetime(2025, 1, 1, tzinfo=timezone.utc)
HORIZON_DAYS = 90


def _sample_keys(con, n: int) -> list[str]:
    """Deterministic customer sample (the encoder's own rule)."""
    pop = con.execute("select count(distinct customer_key) from customer_events").fetchone()[0]
    thr = max(1, int(round(3 * n / pop * 1_000_000)))
    rows = con.execute(
        f"select customer_key from customer_events where hash(customer_key) % 1000000 < {thr} "
        "group by customer_key order by hash(customer_key)"
    ).fetchall()
    keys = [r[0] for r in rows]
    return keys[: 3 * n]


def main() -> int:
    import duckdb

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--customers", type=int, default=2000)
    ap.add_argument("--as-of", default="2025-01-01")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "path_a").mkdir(exist_ok=True)
    (out / "path_b").mkdir(exist_ok=True)

    as_of = datetime.fromisoformat(a.as_of).replace(tzinfo=timezone.utc)
    as_of_s = as_of.strftime("%Y-%m-%dT%H:%M:%S+00:00")

    con = duckdb.connect(str(STORE), read_only=True)
    keys = _sample_keys(con, a.customers)
    n_sampled = len(keys)
    print(f"[sample] population {con.execute('select count(distinct customer_key) from customer_events').fetchone()[0]} -> {n_sampled} sampled customers")

    # --- path_b: the canonical stream (events with ts <= as_of) ---
    keys_sql = ",".join(f"'{k}'" for k in keys)
    stream = con.execute(
        f"select customer_key, event_ts, event_type, value, source_table, event_attributes "
        f"from customer_events where customer_key in ({keys_sql}) "
        f"and CAST(event_ts AS TIMESTAMPTZ) <= '{as_of_s}' "
        "order by customer_key, event_ts"
    ).pl()
    print(f"[path_b] {stream.height} events across {stream['customer_key'].n_unique()} customers")

    stream.write_parquet(out / "path_b" / "path_b_customer_event_stream.parquet")

    # --- wide table: per-customer aggregates from events (ts <= as_of) + static columns ---
    ev = stream.with_columns(
        pl.col("event_ts").str.to_datetime(time_zone="UTC").alias("ts")
    )
    hist = ev.filter(pl.col("ts") <= as_of)
    agg = hist.group_by("customer_key").agg(
        pl.len().alias("n_events"),
        (pl.col("event_type") == "order_placed").sum().alias("n_orders"),
        (pl.col("event_type") == "order_returned").sum().alias("n_returns"),
        (pl.col("event_type") == "page_view").sum().alias("n_views"),
        (pl.col("event_type") == "add_to_cart").sum().alias("n_carts"),
        (pl.col("event_type") == "search").sum().alias("n_searches"),
        (pl.col("event_type") == "product_view").sum().alias("n_product_views"),
        pl.col("value").sum().alias("purchase_value"),
        pl.col("ts").max().alias("last_event_ts"),
        pl.col("ts").min().alias("first_event_ts"),
    )

    # static customer columns (P8: read from the stream's own signup events, not the customers table)
    signup = hist.filter(pl.col("event_type") == "customer_signup")
    static = signup.group_by("customer_key").agg(
        pl.col("event_attributes").first().alias("attrs")
    )
    import json as _json

    def _field(s, k):
        try:
            return _json.loads(s).get(k)
        except Exception:
            return None

    static = static.with_columns(
        pl.col("attrs")
        .map_elements(lambda s: _field(s, "loyalty_tier"), return_dtype=pl.Utf8)
        .alias("loyalty_tier"),
        pl.col("attrs")
        .map_elements(lambda s: _field(s, "acquisition_channel"), return_dtype=pl.Utf8)
        .alias("acquisition_channel"),
        pl.col("attrs")
        .map_elements(lambda s: _field(s, "lifecycle_stage"), return_dtype=pl.Utf8)
        .alias("lifecycle_stage"),
    ).select("customer_key", "loyalty_tier", "acquisition_channel", "lifecycle_stage")

    # --- labels: orders after as_of (forward 90 days) ---
    fwd_end = as_of + timedelta(days=HORIZON_DAYS)
    fwd_end_s = fwd_end.strftime("%Y-%m-%dT%H:%M:%S+00:00")
    fwd_start_s = as_of_s
    orders = con.execute(
        f"select customer_id, order_ts, gross_margin, revenue from orders "
        f"where customer_id in ({keys_sql}) "
        f"and CAST(order_ts AS TIMESTAMPTZ) >= '{fwd_start_s}' and CAST(order_ts AS TIMESTAMPTZ) < '{fwd_end_s}'"
    ).pl()
    orders = orders.with_columns(
        pl.col("order_ts").str.to_datetime(time_zone="UTC").alias("ts")
    )
    lbl = orders.group_by("customer_id").agg(
        pl.len().alias("y_orders_90"),
        pl.col("gross_margin").sum().alias("y_margin_90"),
        pl.col("revenue").sum().alias("y_value_90"),
        pl.col("ts").min().alias("first_fwd_order"),
    )
    all_customers = pl.DataFrame({"customer_key": keys})
    lbl = all_customers.join(lbl, left_on="customer_key", right_on="customer_id", how="left")
    lbl = lbl.with_columns(
        pl.col("y_orders_90").fill_null(0).alias("y_orders_90"),
        pl.col("y_margin_90").fill_null(0.0).alias("y_margin_90"),
        pl.col("y_value_90").fill_null(0.0).alias("y_value_90"),
    )
    # churn: no order in the forward window; next days: days to first forward order (or 90+)
    lbl = lbl.with_columns(
        (pl.col("y_orders_90") == 0).cast(pl.Int8).alias("y_churn_90"),
        (
            (pl.col("first_fwd_order") - pl.lit(as_of).cast(pl.Datetime(time_zone="UTC")))
            .dt.total_days()
            .cast(pl.Int64)
            .fill_null(HORIZON_DAYS)
        ).alias("y_next_days_90"),
    ).drop("first_fwd_order")

    # --- wide table ---
    wide = agg.join(static, on="customer_key", how="left").join(lbl, on="customer_key", how="left")
    # numeric-only features for the traditional arm (drop labels)
    wide = wide.select(
        "customer_key",
        "loyalty_tier",
        "acquisition_channel",
        "lifecycle_stage",
        "n_events",
        "n_orders",
        "n_returns",
        "n_views",
        "n_carts",
        "n_searches",
        "n_product_views",
        "purchase_value",
        "last_event_ts",
        "first_event_ts",
        "y_churn_90",
        "y_margin_90",
        "y_value_90",
        "y_orders_90",
        "y_next_days_90",
    )

    wide.write_parquet(out / "path_a" / "path_a_wide_table.parquet")
    wide.select(
        [c for c in wide.columns if not c.startswith("y_")]
    ).write_parquet(out / "path_a" / "customer_features.parquet")
    wide.select([c for c in wide.columns if c == "customer_key" or c.startswith("y_")]).write_parquet(
        out / "path_a" / "customer_labels.parquet"
    )

    manifest = {
        "name": "customer_v1_real",
        "as_of": a.as_of,
        "window": {"start": "2023-01-02", "days": 540},
        "paths": {
            "B": {"stream": "path_b/path_b_customer_event_stream.parquet"},
            "A": {
                "description": "traditional supervised wide table (derived from the real store)",
                "features": "path_a/customer_features.parquet",
                "labels": "path_a/customer_labels.parquet",
                "wide": "path_a/path_a_wide_table.parquet",
                "rows": wide.height,
                "columns": wide.width,
                "engine": {"requested": "cpu", "used": "cpu", "note": ""},
            },
        },
        "provenance": {
            "source": "data/duckdb/customer_event_stream.parquet (the 120k-customer simulated store)",
            "as_of": a.as_of,
            "n_sampled_customers": n_sampled,
            "horizon_days": HORIZON_DAYS,
            "sample_rule": "hash(customer_key) % 1e6 < 3*customers/population",
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    truth = {
        "customers": [
            {"customer": k, "y_churn_90": int(lbl.filter(pl.col("customer_key") == k)["y_churn_90"][0])}
            for k in keys[:100]
        ],
        "as_of": a.as_of,
        "horizon_days": HORIZON_DAYS,
    }
    (out / "reference_truth.json").write_text(json.dumps(truth, indent=2) + "\n")

    con.close()
    print(f"[done] {wide.height} customers -> {out}")
    print(f"  path_b: {stream.height} events")
    print(f"  path_a: {wide.height} rows x {wide.width} cols")
    print(f"  labels: churn_90={wide['y_churn_90'].mean():.2f}, margin_90={wide['y_margin_90'].sum():.0f}, value_90={wide['y_value_90'].sum():.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
