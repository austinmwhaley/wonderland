#!/usr/bin/env python3
"""The calibrated ladder (L0/L1/L2): streams whose achievable margin vs the 1-gram is KNOWN.

Why: on i.i.d. and first-order Markov streams the 1-gram is Bayes-optimal, so no model can win
there — those are *controls*. The simplest DISCRIMINATING case is an order-2 process, where the
1-gram is provably suboptimal and the oracle headroom is a closed-form entropy gap.

    python scripts/gen_ladder.py --out /tmp/opencode/ladder
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

TYPES = ("A", "B", "C")


def _emit(pid: int, kinds: list[str], start_ts: int, gap: int) -> list[dict]:
    return [
        {
            "customer_key": f"c{pid:06d}",
            "event_ts": start_ts + i * gap,
            "event_type": k,
            "value": 0.0,
            "source_table": "ladder",
            "event_attributes": "{}",
        }
        for i, k in enumerate(kinds)
    ]


DAY_S = 86400  # seconds per day (unit constant for the synthetic ladder fixture)


def build(rung: str, rng, n_customers: int, n_events: int, f1, f2):
    rows = []
    start = 1704067200  # 2024-01-01
    gap = int(
        2.5 * DAY_S
    )  # principle-ok: known-truth fixture parameter, not a production cadence assumption
    for pid in range(1, n_customers + 1):
        kinds = [TYPES[int(rng.integers(0, 3))]]
        if rung == "L0":
            kinds += [TYPES[int(rng.integers(0, 3))] for _ in range(n_events - 1)]
        elif rung == "L1":
            for _ in range(n_events - 1):
                kinds.append(f1[kinds[-1]])
        else:  # L2
            kinds.append(TYPES[int(rng.integers(0, 3))])
            while len(kinds) < n_events:
                kinds.append(f2[(kinds[-2], kinds[-1])])
        rows.extend(_emit(pid, kinds, start, gap))
    df = pl.DataFrame(rows).with_columns(
        pl.from_epoch(pl.col("event_ts"), time_unit="s")
        .dt.strftime("%Y-%m-%dT%H:%M:%S.%6f")
        .alias("event_ts")
    )
    return df


def headroom(df: pl.DataFrame, order: int) -> dict:
    """Empirical conditional entropies: H(next|last) and H(next|last2), in nats."""
    keys = df["customer_key"].to_numpy()
    types = df["event_type"].to_numpy()
    i = np.arange(len(types))
    b = np.ones(len(types), bool)
    b[1:] = keys[1:] != keys[:-1]
    ok2 = ~b & (i > 0)
    ok3 = ~b & (i > 1) & ~np.concatenate([[True], b[1:]])

    def cond_entropy(last_idx, next_idx):
        pairs = {}
        for a, c in zip(last_idx, next_idx, strict=False):
            pairs.setdefault(a, {})
            pairs[a][c] = pairs[a].get(c, 0) + 1
        total = sum(sum(v.values()) for v in pairs.values())
        h = 0.0
        for a, dist in pairs.items():
            n = sum(dist.values())
            pa = n / total
            h += -pa * sum((c / n) * np.log(c / n) for c in dist.values())
        return float(h), total

    h1, n1 = cond_entropy(types[i[ok2] - 1], types[i[ok2]])
    h2, n2 = cond_entropy(
        np.array([f"{a}{c}" for a, c in zip(types[i[ok3] - 2], types[i[ok3] - 1], strict=False)]),
        types[i[ok3]],
    )
    return {
        "H_next_given_last": round(h1, 6),
        "H_next_given_last2": round(h2, 6),
        "headroom_nats": round(h1 - h2, 6),
        "n_bigram": n1,
        "n_trigram": n2,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/opencode/ladder")
    ap.add_argument("--customers", type=int, default=5000)
    ap.add_argument("--events", type=int, default=200)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    out = Path(a.out)
    rng = np.random.default_rng(a.seed)

    f1 = {t: TYPES[(i + 1) % 3] for i, t in enumerate(TYPES)}
    f2 = {
        (p, c): TYPES[(TYPES.index(p) + 2 * TYPES.index(c) + 1) % 3] for p in TYPES for c in TYPES
    }

    report = {}
    for rung in ("L0", "L1", "L2"):
        df = build(rung, rng, a.customers, a.events, f1, f2)
        d = out / rung
        (d / "path_b").mkdir(parents=True, exist_ok=True)
        dst = d / "path_b" / "path_b_customer_event_stream.parquet"
        df.write_parquet(dst)
        manifest = {
            "name": f"ladder_{rung}",
            "as_of": "2025-01-01",
            "window": {"start": "2024-01-01", "days": 540},
            "paths": {"B": {"stream": "path_b/path_b_customer_event_stream.parquet"}},
            "counts": {"customers": a.customers, "events": int(df.height)},
            "domain": f"ladder_{rung}",
        }
        (d / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        report[rung] = {"events": int(df.height), **headroom(df, 2 if rung == "L2" else 1)}
        print(rung, report[rung])
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
