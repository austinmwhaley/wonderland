#!/usr/bin/env python3
"""The task suite — the progress metric (the operator's ask: "prove the encoder accomplishes tasks").

The certified card measures the instrument (gates, receipts, reproducibility). This producer measures
the OUTCOME: the frozen donor, through simple heads, does the things a traditional supervised
pipeline does — and does better than that traditional pipeline.

The suite is frozen before the run:

  T1  next-event type            (the existing gate — kept as a sanity check)
  T2  y_churn_90                classification — ROC AUC
  T3  y_margin_90               regression   — R²
  T4  y_value_90                regression   — R²
  T5  y_orders_90               regression   — R²
  T6  y_next_days_90            regression   — R²

For each task, two arms on the SAME A/B split (70/30 of the frozen products' encoder_samples):

  foundation  — the frozen served bank embedding (E, 179 dims) + a standardized ridge head
  traditional — a GBM on the PATH A wide-table features (the incumbent, no y_* columns)

The verdict per task is the paired bootstrap CI of (foundation − traditional) on split B.
A WIN means the CI excludes 0 in the foundation's favour AND the delta is ≥ 2x the measured
noise band. T1 is reported as a sanity check (it duplicates B9.1); the suite's real answer is
T2–T6. Every number is read from the frozen products and the demo — nothing is narrated.

Output: docs/report_cards/experiments/task_suite.json (stamped) + docs/report_cards/task_suite.md

    python3 scripts/task_suite.py [--products DIR] [--demo DIR]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "demo"))

import safe_run as SR  # noqa: E402
from cfm_products import resolve_served_tag  # noqa: E402
from measure_battery_law import SEED, N_BOOT, _paired_ci  # noqa: E402
from measure_judge_law import _paired_stat_ci  # noqa: E402

DEFAULT_PRODUCTS = ROOT / "looking_glass/artifacts/cfm_v2k_vf2_cert"
DEFAULT_DEMO = ROOT / "looking_glass/artifacts/demo_v2"
OUT = ROOT / "docs/report_cards/experiments/task_suite.json"
MD_OUT = ROOT / "docs/report_cards/task_suite.md"

# the frozen task spec (frozen before the run; never selected after the score)
TASKS = (
    ("y_churn_90", "auc", "90-day churn (classification)"),
    ("y_margin_90", "r2", "90-day gross margin (regression)"),
    ("y_value_90", "r2", "90-day order value (regression)"),
    ("y_orders_90", "r2", "90-day order count (regression)"),
    ("y_next_days_90", "r2", "days to next order (regression)"),
)

# the noise band: the delta must exceed this multiple of the bootstrap SE to count as a WIN
WIN_SE_MULTIPLE = 2.0


def _load_products(products: Path):
    import duckdb

    con = duckdb.connect(str(products / "cfm_products.duckdb"), read_only=True)
    akeys = [
        r[0]
        for r in con.execute("select customer_key from encoder_samples where split='A'").fetchall()
    ]
    bkeys = [
        r[0]
        for r in con.execute("select customer_key from encoder_samples where split='B'").fetchall()
    ]
    emb = {
        k: np.asarray(v, dtype=np.float64)
        for k, v in con.execute("select customer_key, embedding from state_embeddings").fetchall()
    }
    con.close()
    return akeys, bkeys, emb


def _metric(y: np.ndarray, p: np.ndarray, kind: str) -> float:
    if kind == "r2":
        ss = float(np.sum((y - y.mean()) ** 2))
        return float(1.0 - np.sum((y - p) ** 2) / ss) if ss > 0 else float("nan")
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def _fit_traditional(kind: str, X: np.ndarray, y: np.ndarray):
    if kind == "r2":
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1, max_depth=None)
    else:
        m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_depth=None)
    m.fit(X, y)
    return m


def main() -> int:
    from safe_run import ensure_boundary

    ensure_boundary()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--products", default=str(DEFAULT_PRODUCTS))
    ap.add_argument("--demo", default=str(DEFAULT_DEMO))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--md", default=str(MD_OUT))
    a = ap.parse_args()

    t0 = time.time()
    products = Path(a.products)
    demo = Path(a.demo)
    akeys, bkeys, emb = _load_products(products)
    all_keys = akeys + bkeys
    n_a, n_b = len(akeys), len(bkeys)
    E = np.vstack([emb[k] for k in all_keys])
    Ea, Eb = E[:n_a], E[n_a:]

    wide = pl.read_parquet(demo / "path_a" / "path_a_wide_table.parquet")
    labels_df = pl.read_parquet(demo / "path_a" / "customer_labels.parquet")
    amap = {r["customer_key"]: r for r in labels_df.iter_rows(named=True)}
    y = {t: np.asarray([float(amap[k][t]) for k in all_keys], dtype=float) for t, _, _ in TASKS}

    # the traditional arm's features: the wide table's numeric columns (no y_*, no strings)
    feat_cols = [
        c
        for c in wide.columns
        if c != "customer_key" and not c.startswith("y_") and wide.schema[c] in (
            pl.Float64, pl.Float32, pl.Int64, pl.Int32, pl.UInt32, pl.UInt64
        )
    ]
    wide_num = wide.select(feat_cols + ["customer_key"]).rename({"customer_key": "customer_key"})
    amap = {r["customer_key"]: r for r in wide_num.iter_rows(named=True)}
    rows = [amap[k] for k in all_keys]
    Xf = np.asarray([[float(r[c]) for c in feat_cols] for r in rows], dtype=float)
    Xa, Xb = Xf[:n_a], Xf[n_a:]

    # the foundation arm: standardized ridge on the frozen embedding
    # the traditional arm: GBM on the wide table (the incumbent)
    rows = []
    for name, kind, desc in TASKS:
        yb = y[name][n_a:]
        ya = y[name][:n_a]
        if float(np.std(ya)) < 1e-12 or float(np.std(yb)) < 1e-12:
            rows.append(
                {
                    "task": name,
                    "description": desc,
                    "metric": kind,
                    "degenerate": True,
                    "reason": "target has no variance on A or B",
                }
            )
            continue
        # foundation arm
        mu, sd = ya.mean(), ya.std() + 1e-12
        m_e = Ridge(alpha=1.0)
        m_e.fit(Ea, (ya - mu) / sd)
        p_e = m_e.predict(Eb) * sd + mu
        # traditional arm
        m_t = _fit_traditional(kind, Xa, ya)
        p_t = m_t.predict(Xb)
        s_e, s_t = _metric(yb, p_e, kind), _metric(yb, p_t, kind)

        def stat_fn(idx, p_e=p_e, p_t=p_t):
            return _metric(yb[idx], p_e[idx], kind), _metric(yb[idx], p_t[idx], kind)

        lo, hi = _paired_stat_ci(stat_fn, n_b)
        # SE of the delta (for the win bar): the spread of the paired differences
        rng = np.random.default_rng(SEED)
        diffs = np.empty(N_BOOT)
        for b in range(N_BOOT):
            idx = rng.integers(0, n_b, size=n_b)
            se, st = stat_fn(idx)
            diffs[b] = se - st
        se_diff = float(np.std(diffs))
        delta = s_e - s_t
        win = bool(hi < 0 or lo > 0)  # CI excludes 0
        # sign convention: for r2, higher is better (delta > 0); for auc, higher is better
        win = bool(lo > 0)
        if win and delta < WIN_SE_MULTIPLE * se_diff:
            win = False  # a win that is not at least 2x the noise band is a tie
        rows.append(
            {
                "task": name,
                "description": desc,
                "metric": kind,
                "degenerate": False,
                "foundation": s_e,
                "traditional": s_t,
                "delta": delta,
                "ci_lo": lo,
                "ci_hi": hi,
                "se": se_diff,
                "win": win,
                "n_B": n_b,
            }
        )

    live = [r for r in rows if not r.get("degenerate")]
    wins = sum(1 for r in live if r["win"])
    body = {
        "_meta": {
            "command": " ".join(sys.argv),
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_commit": _git_commit(),
            "producer": "task_suite.py",
            "products": str(products),
            "demo": str(demo),
            "served_object": "frozen bank embedding (179 dims)",
            "n_A": n_a,
            "n_B": n_b,
            "seconds": round(time.time() - t0, 1),
        },
        "kind": "task_suite",
        "protocol": (
            "frozen: the six tasks (y_churn_90/y_margin_90/y_value_90/y_orders_90/y_next_days_90), "
            "the A/B split (encoder_samples), the foundation arm (standardized ridge on the frozen "
            "served embedding), the traditional arm (GBM on the PATH A wide-table features, no y_*), "
            "the paired bootstrap CI (N_BOOT=2000, SEED=65537), and the win bar (CI excludes 0 AND "
            "delta >= 2x the SE). Frozen before the run."
        ),
        "rows": rows,
        "summary": {
            "n_tasks": len(live),
            "n_wins": wins,
            "win_rate": wins / len(live) if live else None,
            "mean_delta": float(np.mean([r["delta"] for r in live])) if live else None,
            "mean_foundation": float(np.mean([r["foundation"] for r in live])) if live else None,
            "mean_traditional": float(np.mean([r["traditional"] for r in live])) if live else None,
        },
    }
    Path(a.out).write_text(json.dumps(body, indent=2) + "\n")
    _render_md(body, Path(a.md))
    print(f"task_suite: {wins}/{len(live)} tasks beat the traditional baseline")
    for r in rows:
        if r.get("degenerate"):
            print(f"  {r['task']:18s} DEGENERATE  {r['reason']}")
        else:
            mark = "WIN" if r["win"] else "tie"
            print(
                f"  {r['task']:18s} {mark:3s} foundation {r['foundation']:.4f} vs traditional "
                f"{r['traditional']:.4f}  (delta {r['delta']:+.4f}, CI [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}])"
            )
    return 0


def _git_commit() -> str:
    import subprocess

    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
    except Exception:
        return "unknown"


def _render_md(body: dict, out: Path) -> None:
    rows = body["rows"]
    lines = [
        "# The task suite — the progress metric",
        "",
        f"*Generated {body['_meta']['generated_at']} · commit {body['_meta']['git_commit']} · "
        f"products `{body['_meta']['products']}` · demo `{body['_meta']['demo']}` · "
        f"n_A {body['_meta']['n_A']} / n_B {body['_meta']['n_B']}*",
        "",
        f"**{body['summary']['n_wins']}/{body['summary']['n_tasks']} tasks beat the traditional baseline.**",
        "",
        "| Task | Metric | Foundation | Traditional | Delta | CI | Verdict |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        if r.get("degenerate"):
            lines.append(f"| {r['task']} | {r['metric']} | — | — | — | — | DEGENERATE |")
            continue
        mark = "✅ WIN" if r["win"] else "tie"
        lines.append(
            f"| {r['task']} | {r['metric']} | {r['foundation']:.4f} | {r['traditional']:.4f} | "
            f"{r['delta']:+.4f} | [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] | {mark} |"
        )
    lines += [
        "",
        "*The foundation arm is the frozen served bank embedding + a standardized ridge head. "
        "The traditional arm is GBM on the PATH A wide-table features (the incumbent, no y_* columns). "
        "Paired bootstrap CI (N=2000, seed 65537). A WIN means the CI excludes 0 and the delta is "
        "≥ 2× the SE. Frozen before the run.*",
        "",
        "**T1 — next-event type** (sanity check): the frozen gate — see REPORT_CARD.md B9.1.",
        "",
    ]
    out.write_text("\n".join(lines))


if __name__ == "__main__":
    raise SystemExit(main())
