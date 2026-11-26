#!/usr/bin/env python3
"""Generate a SECOND synthetic event stream for the cross-stream foundation test.

The customer stream (`demo_v2`) is a retail/ecommerce prototype. A foundation claim needs the
SAME recipe to work on a structurally different domain: different event vocabulary, different
attributes, different dynamics, and a next-event that depends on STATE (plan, engagement), not
only on the last event.

This writes the canonical six-column frame + a manifest the producers understand:

    customer_key, event_ts, event_type, value, source_table, event_attributes

Domain: B2B SaaS product telemetry.
    signup -> login <-> feature_use -> (invite) -> upgrade / downgrade -> renewal / cancel
    plus support `ticket` events. `value` carries MRR on billing events.

    python scripts/gen_synthetic_stream.py --out looking_glass/artifacts/saas_synth \
        --customers 5000 --days 540 --as-of 2025-01-01 --seed 11
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

PLANS = ("free", "pro", "enterprise")
REGIONS = ("na", "emea", "apac")
CHANNELS = ("inbound", "outbound", "partner")


def _customer_events(rng, start_ts: int, days: int, pid: int) -> list[dict]:
    """One customer's timeline. Every event carries the fields a real schema would."""
    plan_i = int(rng.choice(3, p=(0.45, 0.40, 0.15)))
    plan = PLANS[plan_i]
    region = REGIONS[int(rng.integers(0, len(REGIONS)))]
    channel = CHANNELS[int(rng.integers(0, len(CHANNELS)))]
    seats = int(max(1, rng.lognormal(1.2, 0.6)))
    # latent engagement: drives login rate and the upgrade/cancel hazard
    eng = float(np.clip(rng.beta(2.0, 3.0) + (0.25 if plan_i else 0.0), 0.02, 0.98))
    mrr = {0: 0.0, 1: 29.0 * seats, 2: 199.0 * seats}[plan_i]

    t = start_ts + int(rng.integers(0, 7 * 86400))
    out: list[dict] = []

    def emit(ts: int, etype: str, value: float = 0.0, **attrs):
        out.append(
            {
                "customer_key": f"c{pid:06d}",
                "event_ts": ts,
                "event_type": etype,
                "value": float(value),
                "source_table": "saas_app",
                "event_attributes": json.dumps(
                    {
                        "plan": plan,
                        "region": region,
                        "channel": channel,
                        "seats": seats,
                        **(
                            {"source": "billing"}
                            if etype in ("renewal", "upgrade", "downgrade")
                            else {}
                        ),
                        **attrs,
                    },
                    separators=(",", ":"),
                ),
            }
        )

    emit(t, "signup", mrr, source="app")
    end = start_ts + days * 86400
    login_gap = 86400.0 / max(eng * 1.2, 0.05)  # engaged customers log in more often
    while t < end:
        # activity in sessions: a login, then some feature use, occasionally a ticket
        t += int(max(3600, rng.exponential(login_gap)))
        if t >= end:
            break
        emit(t, "login")
        for _ in range(int(rng.poisson(2.0 + 6.0 * eng))):
            t += int(max(30, rng.exponential(900)))
            if t >= end:
                break
            emit(t, "feature_use", 0.0, feature=f"f{int(rng.integers(0, 7))}")
        if rng.random() < 0.06 * (1 - eng) + 0.01:
            t += int(max(60, rng.exponential(3600)))
            if t < end:
                emit(t, "ticket", 0.0, severity=int(rng.integers(1, 4)))
        # commercial events: upgrades for engaged free/pro users, churn for disengaged ones
        if rng.random() < 0.004 * eng and plan_i < 2:
            t += int(max(60, rng.exponential(7200)))
            if t < end:
                plan_i += 1
                plan = PLANS[plan_i]
                seats = int(max(seats, rng.lognormal(1.4, 0.5)))
                mrr = {0: 0.0, 1: 29.0 * seats, 2: 199.0 * seats}[plan_i]
                emit(t, "upgrade", mrr)
        if plan_i > 0 and rng.random() < 0.002 * (1 - eng):
            t += int(max(60, rng.exponential(7200)))
            if t < end:
                plan_i -= 1
                plan = PLANS[plan_i]
                mrr = {0: 0.0, 1: 29.0 * seats, 2: 199.0 * seats}[plan_i]
                emit(t, "downgrade", mrr)
        if plan_i > 0 and rng.random() < 0.0015 * (1 - eng) ** 2:
            t += int(max(60, rng.exponential(7200)))
            if t < end:
                emit(t, "cancel", -mrr)
                break
    # monthly renewals for paid customers
    if plan_i > 0:
        rt = start_ts + 30 * 86400
        while rt < min(end, t):
            if rng.random() < 0.97:
                emit(rt, "renewal", mrr)
            rt += 30 * 86400
    out.sort(key=lambda r: r["event_ts"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--customers", type=int, default=5000)
    ap.add_argument("--days", type=int, default=540)
    ap.add_argument("--as-of", default="2025-01-01")
    ap.add_argument("--start", default="2024-01-01")
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()

    import datetime as dt

    start = dt.datetime.fromisoformat(a.start).replace(tzinfo=dt.timezone.utc)
    start_ts = int(start.timestamp())
    rng = np.random.default_rng(a.seed)
    rows: list[dict] = []
    for pid in range(1, a.customers + 1):
        rows.extend(_customer_events(rng, start_ts, a.days, pid))

    df = (
        pl.DataFrame(rows)
        # CANONICAL CONTRACT: `event_ts` is ISO-8601 TEXT (demo_v2: "2024-01-01T00:00:00.000000").
        # A Datetime here broke ingestion downstream (a strict strptime raised) — emit exactly
        # the shape the contract names.
        .with_columns(
            pl.from_epoch(pl.col("event_ts"), time_unit="s")
            .dt.strftime("%Y-%m-%dT%H:%M:%S.%6f")
            .alias("event_ts")
        )
        .sort(["customer_key", "event_ts", "event_type"])
    )

    out = Path(a.out)
    (out / "path_b").mkdir(parents=True, exist_ok=True)
    dst = out / "path_b" / "path_b_customer_event_stream.parquet"
    df.write_parquet(dst)
    manifest = {
        "name": "saas_synth_v1",
        "as_of": a.as_of,
        "window": {"start": a.start, "days": a.days},
        "paths": {"B": {"stream": "path_b/path_b_customer_event_stream.parquet"}},
        "counts": {"customers": int(df["customer_key"].n_unique()), "events": int(df.height)},
        "domain": "b2b_saas_telemetry",
        "seed": a.seed,
        "generator": "scripts/gen_synthetic_stream.py",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    # FAIL SAFE: the stream must be readable by the pipeline's own reader before anyone trains
    # on it — a schema slip found after a 40-minute run is exactly the waste this prevents.
    import sys as _sys

    _sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from looking_glass.cfm_config import CFMConfig as _C
    from looking_glass.cfm_data import _read_stream as _rs

    _back = _rs(_C(db=str(dst), sample_customers=None))
    assert _back.height == df.height, f"read-back row mismatch: {_back.height} != {df.height}"
    assert {"customer_key", "event_ts", "event_type"} <= set(_back.columns), _back.columns
    print(
        f"{out}: {manifest['counts']['customers']} customers, "
        f"{manifest['counts']['events']:,} events, as_of {a.as_of}"
    )
    print("event types:", df["event_type"].value_counts().sort("count", descending=True).rows())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
