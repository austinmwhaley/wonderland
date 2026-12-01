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


DAY_S = 86400  # seconds per day (unit constant for the synthetic stream generator)


def _customer_events(rng, start_ts: int, days: int, pid: int) -> list[dict]:
    """One customer's timeline as a STATE-DEPENDENT event process.

    DEC-688: the first version made every session start with a `login`, so the first event
    after any cutoff was ~98% `login` — a degenerate next-event target that no model can be
    fairly tested on. Here each step DRAWS the next event type from a distribution that
    depends on the customer's latent state (plan + engagement), so the target after a random
    cutoff is varied by construction — which is the property this stream exists to test.
    """
    plan_i = int(rng.choice(3, p=(0.45, 0.40, 0.15)))
    plan = PLANS[plan_i]
    region = REGIONS[int(rng.integers(0, len(REGIONS)))]
    channel = CHANNELS[int(rng.integers(0, len(CHANNELS)))]
    seats = int(max(1, rng.lognormal(1.2, 0.6)))
    eng = float(np.clip(rng.beta(2.0, 3.0) + (0.25 if plan_i else 0.0), 0.02, 0.98))
    mrr = {0: 0.0, 1: 29.0 * seats, 2: 199.0 * seats}[plan_i]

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

    t = start_ts + int(
        rng.integers(0, 7 * DAY_S)
    )  # principle-ok: synthetic generator parameter, not a production cadence assumption
    emit(t, "signup", mrr, source="app")
    end = start_ts + days * DAY_S
    # mean inter-event gap: engaged customers act several times a week, others rarely
    mean_gap = DAY_S * (0.8 + 12.0 * (1.0 - eng))
    while t < end:
        t += int(max(600, rng.exponential(mean_gap)))
        if t >= end:
            break
        # state-dependent type draw (paid customers can churn/renew; free ones upgrade)
        p_login = 0.16 + 0.30 * (1.0 - eng)
        p_feat = 0.40 + 0.25 * eng
        p_ticket = 0.05 + 0.10 * (1.0 - eng)
        p_up = 0.05 * eng if plan_i < 2 else 0.0
        p_down = 0.02 * (1.0 - eng) if plan_i > 0 else 0.0
        p_cancel = 0.015 * (1.0 - eng) ** 2 if plan_i > 0 else 0.0
        p_renew = 0.08 if plan_i > 0 else 0.0
        probs = np.array([p_login, p_feat, p_ticket, p_up, p_down, p_cancel, p_renew], float)
        probs = probs / probs.sum()
        kind = int(rng.choice(7, p=probs))
        if kind == 6:  # renewal, monthly cadence
            emit(t, "renewal", mrr)
        elif kind == 3:
            plan_i += 1
            plan = PLANS[plan_i]
            mrr = {0: 0.0, 1: 29.0 * seats, 2: 199.0 * seats}[plan_i]
            emit(t, "upgrade", mrr)
        elif kind == 4:
            plan_i -= 1
            plan = PLANS[plan_i]
            mrr = {0: 0.0, 1: 29.0 * seats, 2: 199.0 * seats}[plan_i]
            emit(t, "downgrade", mrr)
        elif kind == 5:
            emit(t, "cancel", -mrr)
            break
        elif kind == 2:
            emit(t, "ticket", 0.0, severity=int(rng.integers(1, 4)))
        elif kind == 1:
            emit(t, "feature_use", 0.0, feature=f"f{int(rng.integers(0, 7))}")
        else:
            emit(t, "login")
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
