# ruff: noqa: F401
"""Looking Glass — the Customer Foundation Model (CFM).

A frozen, versioned, causal state function:

        state_c(t) = CFM_version( events of customer c with timestamp <= t )

Multi-objective self-supervised encoder (no labels), frozen after training.
Customers are partitioned into disjoint samples: A (encoder training) and B
(plugin training); A and B never overlap.

Products (DuckDB):
  * customer_state          -- the STATE for every customer, with as_of.
                                                           Holds the recurrence state H, the public
                                                           embedding S, and as_of so we know whether to
                                                           fade() (time passed, no events) or absorb()
                                                           (new events arrived).
  * anchor_embeddings -- point-in-time EMBEDDINGS S_c(anchor) for
                                                           sample-B customers at past anchor dates, used
                                                           as inputs to plugin training.

State ops:
  fade(H, dt)            -- decay the state when no events occurred for dt.
  absorb(model, H, evs)  -- push new events through the recurrence (O(#events)).
  StateStore.advance()   -- load state, fade to first new event, absorb, upsert.

Objectives (self-supervised): next-event type, next-entity, time-to-next-event,
contrastive, masked-event reconstruction, redundancy (VICReg). Plug in more.

CLI:
  python -m looking_glass.customer_foundation_model all --db <duckdb> --customers 500
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F

from looking_glass.cfm_config import (
    AT,
    CFMConfig,
    EMBED_DIM,
    GAMMA_MAX,
    LN2,
    STREAM_TABLE,
    TIME_UNIT_SECONDS,
    _expert_biases,
    _f,
    _h,
    _seed_everything,
    _to_epoch,
    apply_set_overrides,
    monthly_split_seed,
    sample_a,
)
from looking_glass.cfm_data import (
    _apply_data_revision,
    _covariates,
    _customer_keys,
    _random_anchor_epochs,
    _read_stream,
    assign_split,
    build_sequences,
    draw_sample,
)
from looking_glass.cfm_model import CFM, EventVocab, MultiScaleSSM, SelectiveSSM, _scan
from looking_glass.cfm_state import StateStore, absorb, build_products, fade
from looking_glass.cfm_training import (
    _collate,
    _combine,
    _jepa_loss,
    _mask_loss_batch,
    _registry,
    _task_losses,
    train_cfm,
)
from looking_glass.cfm_validation import _causal, _next_event_acc, _objective_metrics, validate


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _print(rows, title):
    print(f"== {title} ==")
    print(f"{'check':46s} {'target':>12s} {'achieved':>16s}  status")
    for x in rows:
        print(
            f"{x['check']:46s} {str(x['target']):>12s} {str(x['achieved']):>16s}  "
            f"{'PASS' if x['ok'] else 'FAIL'}"
        )
    n = sum(1 for x in rows if x["ok"])
    print(f"completion: {n}/{len(rows)} ({100 * n / len(rows):.0f}%)")


def _resolve_registry(out: Path, tag: str | None):
    """(tag, registry meta): newest registry unless tag is given. Single
    resolution rule for every consumer (products rebuild, portfolio grade)."""
    import glob as _glob
    import json as _json

    regs = _glob.glob(str(out / "registry_*.json"))
    if not regs:
        raise SystemExit(f"no registry found in {out}; train first (or fix --out-dir)")
    if tag is None:
        reg_path = max(regs, key=lambda q: Path(q).stat().st_mtime)
        meta = _json.loads(Path(reg_path).read_text())
        tag = meta["tag"]
    else:
        reg_path = out / f"registry_{tag.replace('.', '_')}.json"
        if not reg_path.exists():
            raise SystemExit(f"registry for tag {tag} not found: {reg_path}")
        meta = _json.loads(reg_path.read_text())
    return tag, meta


def _replay_run_cfg(meta, rcfg, out: Path, cfg, anchors=None, sample_b=None):
    """Replay a run's registry config onto a freshly loaded encoder config —
    the ONE place registry -> live config happens (products + portfolio)."""
    run_cfg = meta.get("config", {})
    # WHOLE-PROTOCOL replay: the registry's config is the recorded protocol (asdict at
    # write time), so set EVERY live field except the output-side ones. The tag is a
    # function of the protocol (objectives, lr, epochs, counter flags, ...): a selective
    # field list silently re-stamps the artifact identity the moment a new protocol axis
    # lands — measured DEC-555 stage 2, a rebuild stamped the defaults onto a
    # counter-on 13-objective run and the judge correctly refused the mismatch.
    # The explicit lines below run AFTER this loop and keep CLI-override precedence.
    _replay_exclude = {"tag", "out_dir", "set_overrides"}
    for _k, _v in run_cfg.items():
        if _k in _replay_exclude or not hasattr(rcfg, _k):
            continue
        setattr(rcfg, _k, _v)
    rcfg.out_dir = str(out)  # write artifacts next to the checkpoint
    # The encoder was trained on `run_cfg["db"]`; the rebuild must read the SAME stream
    # (otherwise the ledger is tallied over a different history than the encoder saw).
    rcfg.db = run_cfg.get("db", rcfg.db)
    rcfg.as_of = run_cfg.get("as_of")
    rcfg.split_seed = run_cfg.get("split_seed", rcfg.split_seed)
    rcfg.sample_customers = run_cfg.get("sample_customers")
    rcfg.sample_a_customers = run_cfg.get("sample_a_customers")
    rcfg.sample_b_customers = (
        sample_b if sample_b is not None else run_cfg.get("sample_b_customers")
    )
    rcfg.n_anchors = anchors if anchors is not None else run_cfg.get("n_anchors", rcfg.n_anchors)
    rcfg.agg_horizons_days = list((meta.get("resolved") or {}).get("agg_horizons_days") or [])
    # Replay the schema-derived fields so the rebuild encodes the SAME inputs the
    # encoder trained on (DEC-383: the ledger and state must be built over the
    # identical stream reading). Without this, `build_products` would use defaults
    # (empty attr/numeric fields, seq_len=128) and publish states that disagree
    # with training — a silent train/serve skew.
    rcfg.seq_len = run_cfg.get("seq_len", rcfg.seq_len)
    rcfg.attr_fields = tuple(run_cfg.get("attr_fields", ()) or ())
    rcfg.numeric_fields = tuple(run_cfg.get("numeric_fields", ()) or ())
    rcfg.exogenous_events = tuple(run_cfg.get("exogenous_events", ()) or ())
    rcfg.action_fields = tuple(run_cfg.get("action_fields", ()) or ())
    # serve_unfaded controls whether state_embeddings are materialized from the
    # pre-fade state (DEC-472). Without this, the rebuild defaults to fading first
    # and publishes decayed embeddings — a silent train/serve skew that corrupts
    # the rl leg (the donor magnitude is scaled by an unknown per-customer scalar).
    rcfg.serve_unfaded = run_cfg.get("serve_unfaded", rcfg.serve_unfaded)
    # state_half_life_days controls how fast idle state decays at the day-1 close
    # (fade) and during daily state updates. A too-short half-life (e.g. 2.44 days)
    # makes the state forget customer-level traits (return propensity, regime
    # structure, churn timing) before they can be read by downstream heads.
    # Replaying it from the registry keeps the fade consistent with training.
    rcfg.state_half_life_days = run_cfg.get("state_half_life_days", rcfg.state_half_life_days)
    # ledger_recency controls whether the ledger's recency part is published.
    # Without this, the rebuild defaults to not publishing the recency measure,
    # which changes the ledger content and the delivery column.
    rcfg.ledger_recency = run_cfg.get("ledger_recency", rcfg.ledger_recency)
    # n_experts determines the number of parallel SSM channels (timescales).
    # More experts = more capacity for the state to encode diverse customer-level
    # traits over different time scales. Replaying it keeps the build consistent
    # with the encoder's architecture.
    rcfg.n_experts = run_cfg.get("n_experts", rcfg.n_experts)
    rcfg.set_overrides = getattr(cfg, "set_overrides", [])
    apply_set_overrides(rcfg)  # explicit --set wins over registry-derived config
    if rcfg.as_of is None:
        print(
            f"WARNING: registry for {meta.get('tag', '?')} has no as_of; "
            "operating on the FULL stream",
            flush=True,
        )
    return rcfg


def _rebuild_products(
    cfg: CFMConfig, tag: str | None = None, anchors: int | None = None, sample_b: int | None = None
):
    """Rebuild the products tables from an EXISTING checkpoint (no retraining).

    Makes the cheap tuning knobs actually cheap: anchors per sample-B customer
    and the sample-B size do NOT affect encoder training — only the products —
    so they can be swept in minutes instead of a ~40-min retrain per try.
    Populations/cutoff/samples are recovered from the run's registry, so the
    rebuild reproduces the same A/B; only the overrides change.
    NOTE: rebuilding resets states -> day-1 states/embeddings are re-closed
    inside build_products (same as the encoder path), so no separate day-1
    daily-state run is needed.
    """
    from looking_glass.cfm_state import build_products, load_frozen_encoder

    out = Path(cfg.out_dir)
    tag, meta = _resolve_registry(out, tag)
    model, rcfg = load_frozen_encoder(tag, out)
    _replay_run_cfg(meta, rcfg, out, cfg, anchors=anchors, sample_b=sample_b)
    df = _read_stream(rcfg)
    keys = _customer_keys(df, rcfg)
    split = assign_split(keys, rcfg)
    s, t = build_products(rcfg, model, None, df, keys, split)
    print(
        f"products rebuilt from {tag}: customer_state={s} training_embeddings={t} "
        f"(anchors/customer={rcfg.n_anchors}, sample_b={rcfg.sample_b_customers})",
        flush=True,
    )
    print(
        "NOTE: states reset and day-1 re-closed through "
        f"as_of={rcfg.as_of} (UTC midnight) by build_products; "
        "days 2..N start with `python -m looking_glass.daily_states`.",
        flush=True,
    )
    return tag


def _portfolio_grade(cfg, tag=None):
    """Grade a FROZEN encoder on its whole self-supervised portfolio
    (DEC-008): per-objective structure-skill vs destroyed data + geometry.
    Exit code doubles as a gate (0 = portfolio PASS)."""
    from looking_glass.cfm_state import load_frozen_encoder
    from looking_glass.portfolio import evaluate as _evaluate

    out = Path(cfg.out_dir)
    tag, meta = _resolve_registry(out, tag)
    model, rcfg = load_frozen_encoder(tag, out)
    _replay_run_cfg(meta, rcfg, out, cfg)
    df = _read_stream(rcfg)
    keys = _customer_keys(df, rcfg)
    split = assign_split(keys, rcfg)
    a_keys = [k for k in keys if split[k] == "A"]
    if rcfg.sample_a_customers is not None:
        a_keys = draw_sample(keys, split, "A", rcfg.sample_a_customers, rcfg.split_seed)
    if not rcfg.agg_horizons_days:
        # registry predates horizon recording — derive from the stream (the
        # same data-derived rule training used), never silently skip agg
        from looking_glass.autotune import derive_agg_horizons

        rcfg.agg_horizons_days, _ = derive_agg_horizons(df)
        print(f"[portfolio] agg horizons derived: {rcfg.agg_horizons_days}", flush=True)
    seqs = build_sequences(df, a_keys, rcfg, split, with_anchors=False)
    res = _evaluate(model, model.vocab, rcfg, seqs, seed=rcfg.seed, tag=tag)
    return 0 if res["ok"] else 1


def _ladder_chosen_rung(as_of: str | None) -> int | None:
    """Sample-A size chosen by this as_of's encoder ladder receipt (if any)."""
    if not as_of:
        return None
    path = Path(__file__).resolve().parent / "artifacts" / "cfm_ladder" / f"summary_{as_of}.json"
    if not path.exists():
        return None
    return int(json.loads(path.read_text())["chosen_rung"])


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(description="Looking Glass — Customer Foundation Model")
    ap.add_argument("cmd", choices=["train", "validate", "all", "products", "portfolio"])
    ap.add_argument(
        "--tag",
        default=None,
        help="products: encoder tag to rebuild from (default: most recent registry)",
    )
    ap.add_argument("--db", default=CFMConfig.db)
    ap.add_argument("--customers", type=int, default=CFMConfig.sample_customers)
    ap.add_argument(
        "--max-sample-customers",
        type=int,
        default=20000,
        help="refuse a request whose implied read (3x --customers) exceeds this; the derived GPU "
        "budget collapses on a large frame (AGENTS.md: data scale and sampling)",
    )
    ap.add_argument(
        "--allow-large-sample",
        action="store_true",
        help="explicitly accept a sample above --max-sample-customers (it will likely OOM)",
    )
    ap.add_argument(
        "--anchors",
        type=int,
        default=None,
        help="anchor dates per sample-B customer (default: 6 for train; registry value for products)",
    )
    ap.add_argument("--epochs", type=int, default=CFMConfig.epochs)
    ap.add_argument("--device", default=CFMConfig.device)
    ap.add_argument(
        "--as-of",
        default=None,
        help="ISO date/datetime: train on events <= this date (point-in-time). "
        "Also rotates the A/B split monthly (monthly re-randomization).",
    )
    ap.add_argument(
        "--sample-a",
        type=int,
        default=None,
        help="encoder training sample size drawn from population A "
        "(default: the as_of ladder receipt's chosen rung; all of A if no receipt)",
    )
    ap.add_argument(
        "--warm-start",
        default=CFMConfig.warm_start,
        help='continue from an earlier compatible checkpoint: "auto" (default; '
        'never future-trained), "none" (scratch), or an explicit tag',
    )
    ap.add_argument(
        "--sample-b",
        type=int,
        default=None,
        help="plugin-training sample size drawn from population B (default: all of B)",
    )
    ap.add_argument(
        "--out-dir",
        default=CFMConfig.out_dir,
        help="artifact directory (default: artifacts/cfm relative to cwd; pass an "
        "explicit path to avoid cwd ambiguity, e.g. looking_glass/artifacts/cfm)",
    )
    ap.add_argument(
        "--set",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help="explicit config override, applied AFTER data-derivation and "
        "recorded in the registry receipt (repeatable), e.g. "
        "--set state_half_life_days=7 --set dim=128",
    )
    a = ap.parse_args(argv)
    # DEC-702: refuse a population-sized read BEFORE it costs 20 minutes and an OOM. The reader
    # samples 3x, so the implied frame is 3 * --customers; the derived GPU allowance depends on
    # MemAvailable, which a large frame lowers.
    _implied = 3 * int(a.customers or 0)
    if _implied > int(a.max_sample_customers) and not a.allow_large_sample:
        raise SystemExit(
            f"refusing: --customers {a.customers} implies a ~{_implied} customer read "
            f"(the reader samples 3x for the A/B split), above --max-sample-customers "
            f"{a.max_sample_customers}. A frame that large lowers MemAvailable and collapses the "
            "derived GPU budget. Climb the sample ladder (start ~1500) or pass "
            "--allow-large-sample explicitly."
        )
    anchors = a.anchors if a.anchors is not None else CFMConfig.n_anchors
    cfg = sample_a(a.customers, anchors, db=a.db, epochs=a.epochs, device=a.device)
    cfg.out_dir = a.out_dir
    cfg.sample_b_customers = a.sample_b
    cfg.warm_start = a.warm_start
    cfg.as_of = a.as_of
    cfg.sample_a_customers = a.sample_a
    cfg.set_overrides = list(a.set or [])
    if a.sample_a is None and a.cmd in ("train", "all"):
        # Sample A is SIZED by the encoder ladder for this as_of (capability
        # vs cost, measured); no receipt -> fall back to all of population A
        # with an explicit warning (run plugins.ladder_sample_a first).
        rung = _ladder_chosen_rung(cfg.as_of)
        if rung is not None:
            cfg.sample_a_customers = rung
            print(
                f"[sample] Sample A = {rung} rows (ladder receipt for as_of={cfg.as_of})",
                flush=True,
            )
        elif cfg.as_of:
            print(
                f"WARNING: no sample-A ladder receipt for as_of={cfg.as_of} — training on ALL of "
                f"population A. Run `python -m plugins.ladder_sample_a --as-of {cfg.as_of}` first "
                f"to size Sample A.",
                flush=True,
            )
    if a.as_of:
        cfg.split_seed = monthly_split_seed(cfg.split_seed, a.as_of)
        print(f"point-in-time as_of={a.as_of}  split_seed={cfg.split_seed}")
    if a.cmd == "products":
        _rebuild_products(cfg, tag=a.tag, anchors=a.anchors, sample_b=a.sample_b)
        return 0
    if a.cmd == "portfolio":
        return _portfolio_grade(cfg, tag=a.tag)
    if a.cmd in ("train", "all"):
        model, vocab, df, keys, split = train_cfm(cfg)
        if getattr(cfg, "skip_products", False):
            # DEC-658: iteration mode — stop after training. No served artifacts are written,
            # so nothing here may be cited as a measurement.
            print(
                f"trained {cfg.tag}: SKIPPED products (skip_products=true — iteration run, "
                "not a receipt)"
            )
            return 0
        s, t = build_products(cfg, model, vocab, df, keys, split)
        print(f"trained {cfg.tag}: customer_state={s} training_embeddings={t}")
    if a.cmd in ("validate", "all"):
        rows, verdict = validate(cfg)
        _print(rows, f"CFM VALIDATION {cfg.tag}")
        print("VERDICT:", "PASS" if verdict else "FAIL")
        return 0 if verdict else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
