"""CFM configuration, constants, shared helpers, and autotune wiring."""

from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

try:
    from looking_glass import autotune as AT
except Exception:  # run as a standalone script
    import importlib.util as _ilu

    _spec = _ilu.spec_from_file_location("cfm_autotune", Path(__file__).with_name("autotune.py"))
    AT = _ilu.module_from_spec(_spec)
    import sys as _sys

    _sys.modules["cfm_autotune"] = AT
    _spec.loader.exec_module(AT)

STREAM_TABLE = "customer_events"
EMBED_DIM = 64
LN2 = math.log(2.0)
# Successor features: predict the DISCOUNTED future at a continuously-sampled
# discount gamma. No human-chosen horizons — the model learns all timescales.
TIME_UNIT_SECONDS = 86400.0  # principle-ok: a day — unit scaling only, not a horizon
GAMMA_MAX = 0.999


def apply_set_overrides(cfg, receipt: dict | None = None) -> dict:
    """Apply explicit ``--set key=value`` overrides AFTER data-derivation.

    Derived values must never silently overwrite an explicit user setting
    (recorded-then-clobbered). Unknown fields fail safe. Returns what was set.
    """
    import ast

    applied = {}
    for raw in getattr(cfg, "set_overrides", None) or {}:
        k, _, v = str(raw).partition("=")
        k = k.strip()
        if not hasattr(cfg, k) or k in ("set_overrides", "tag"):
            raise SystemExit(f"--set: unknown or reserved config field: {k!r}")
        cur = getattr(cfg, k)
        s = v.strip()
        # `--set flag=true/false` arrives as text; ast uses capitalised
        # True/False, so coerce against the FIELD's own type. Silently keeping
        # the string made bool fields always-truthy ("false" is truthy) — every
        # boolean override was a no-op (DEC-047).
        if isinstance(cur, bool):
            low = s.lower()
            if low in ("true", "1", "yes", "on"):
                val = True
            elif low in ("false", "0", "no", "off"):
                val = False
            else:
                raise SystemExit(f"--set {k}: expected a boolean, got {s!r}")
        else:
            try:
                val = ast.literal_eval(s)
            except (ValueError, SyntaxError):
                # Numeric text that literal_eval rejects ("25000s", "1e3."): coerce against
                # the FIELD's type, but a value that cannot be coerced is a REJECTION with
                # the field named, not a raw ValueError traceback from float()/int().
                try:
                    if isinstance(cur, int) and not isinstance(cur, bool):
                        val = int(float(s))
                    elif isinstance(cur, float):
                        val = float(s)
                    else:
                        val = s
                except (TypeError, ValueError):
                    raise SystemExit(
                        f"--set {k}: {s!r} is not a valid {type(cur).__name__}"
                        f" (current value {cur!r})"
                    ) from None
        if isinstance(cur, tuple) and isinstance(val, str):
            # A comma-separated declaration for a tuple field (`--set effect_actions=offer`,
            # or `offer,freq`): a switch whose only accepted spelling is a tuple literal is a
            # switch that is OFF — the `effect` objective sat unreachable this way (DEC-449).
            # A value declaring nothing is a rejection, never an empty tuple.
            parts = tuple(x.strip() for x in val.split(",") if x.strip())
            if not parts:
                raise SystemExit(f"--set {k}: {s!r} declares no values for a tuple field")
            val = parts
        if cur is not None and not isinstance(val, type(cur)):
            # An int literal into a float field (`--set gpu_mem_limit_gb=20`) is a
            # widening, not a type error — rejecting it made the very fix command this
            # module prints fail. Same defect class as the bool coercion (DEC-047).
            if isinstance(cur, float) and isinstance(val, int) and not isinstance(val, bool):
                val = float(val)
            else:
                raise SystemExit(
                    f"--set {k}: {val!r} ({type(val).__name__}) does not match field"
                    f" type {type(cur).__name__}"
                )
        setattr(cfg, k, val)
        applied[k] = val
        if receipt is not None:
            receipt.setdefault("overrides", {})[k] = val
    if applied:
        print(f"[set] explicit overrides applied: {applied}", flush=True)
    return applied


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------
@dataclass
class CFMConfig:
    db: str = "data/arrow/customer_event_stream.feather"
    table: str = STREAM_TABLE
    out_dir: str = "artifacts/cfm"
    # v2.2.0: portfolio-rigorous training — held-out COMBINED objective selects
    # the kept state (was: next-CE alone), two new self-supervised objectives
    # (`query` = read-at-time, `agg` = exact multi-horizon window targets),
    # `sf` phi is event-agnostic by default, and every train emits a portfolio
    # receipt (per-objective structure-skill + geometry, DEC-008/DEC-009).
    # v2.3.0: Kendall uncertainty weighting replaced by DWA (rate-of-change
    # weights) as the default balancer — the production run measured s-runaway
    # (redundancy s ~ -9, negative combined contributions) and geometry
    # collapse; DWA is scale-free and works on non-bounded losses (DEC-014).
    # v2.4.0: variance-floor objective added (VICReg-style hinge on per-dim
    # std of the projected state) — twice-measured geometry collapse
    # (eff-rank 0.23-0.26 x null) showed decorrelation alone never treats
    # scale collapse; the floor is the direct lever (DEC-015).
    # v2.5.0: `rank` objective — the graded metric (participation ratio of the
    # centered batch covariance) becomes a training pressure; governor selects
    # on the STATIONARY equal-weight held-out sum (DWA weights drive training
    # only — the selection metric must not change definition between evals).
    # v2.6.0: scale-free DWA (each task's loss divided by its own EMA before
    # weighting — dimensionless contributions; sf's discounted-sum scale
    # measured at 94% of gradient mass while failing to learn) + sf yardstick
    # fixed via target-variance R² (DEC-018) -> sf re-enters the gate.
    # v2.7.0: cross-batch memory bank + closed-loop geometry governor
    # (DEC-019): redundancy/variance penalties now ALSO computed over a FIFO
    # bank of recent states (population-global; the batch-only versions
    # couldn't see population collapse — measured ratio 0.213 vs bar 0.30),
    # and the bank geometry multiplier is driven in closed loop by the bank's
    # own eff-rank (ramp below 0.32, back off above — replaces the manual
    # geometry_boost sweep).
    # v2.8.0: barrier geometry (log-det on the bank covariance — infinite
    # wall at collapse, replaces the soft tau-hinge as the primary) +
    # grouped PCGrad (geometry-family vs predictive-family conflict
    # resolution; 2 grouped backwards, not 13 pairwise — DEC-020).
    # v2.8.1: bank FIFO fixed to ROWS (was 8 chunks = 512 rows on a 17k
    # population); the rank-pressure cap was effectively removed — the closed
    # loop applies real pressure (measured: lambda pinned at 50 the whole
    # run with rank 0.10 vs target 0.32). (DEC-021)
    # v2.9.0: whitened donor readout (DEC-022). Conclusive evidence (v2.8.1:
    # unclamped lambda 1e6 + barrier + full bank, predictive skills at
    # all-time bests, eff-rank STILL 2.59): collapse is the recurrence's
    # solution structure — training-side pressure cannot fix it. The donor
    # boundary whitens the CONSUMED representation (z = (h-mu) Sigma^-1/2,
    # frozen from held-out states): linear heads span the same class, the
    # graded geometry becomes full-rank by construction, zero training risk.
    # v3.0.0: dual-velocity encoder (DEC-025) — n_experts=2 with spread
    # delta_bias init (fast/slow timescales), ortho-loss between expert state
    # components, rolling EMA whitening, trajectory graded on the slow state.
    version: str = "0.11.0"  # encoder code version (pre-1.0 semver: MAJOR.MINOR.PATCH)
    revision: int = 1  # data/score revision (r)
    sample_customers: int | None = 500  # working base: first N customers (populations live here)
    split_a_frac: float = 0.7
    # Populations (assign_split): disjoint monthly pools A and B.
    # Samples: drawn FROM each population for compute efficiency — as small as
    # possible, large enough for signal (sizes come from the ladders). None = use
    # the whole population (previous behavior).
    sample_a_customers: int | None = None  # encoder training sample from population A
    sample_b_customers: int | None = None  # plugin-training sample from population B
    # Warm-start / continual: "auto" continues from the most recent COMPATIBLE
    # checkpoint with as_of <= this run's as_of (never future-trained data),
    # "none" trains from scratch, or name a tag explicitly. Same objective as
    # scratch (all data <= as_of), so the governor still decides convergence —
    # warm init just gets there in fewer steps (no quality sacrifice by design).
    warm_start: str = "auto"
    warm_from: str | None = None  # recorded: which checkpoint we continued from
    split_seed: int = 7
    # Point-in-time training: when set (ISO date/datetime), the stream is cut to
    # events <= as_of before keys/split/anchors/training. Production monthly runs
    # pass the 1st of the month. None = full stream (backward compatible).
    as_of: str | None = None
    seq_len: int = 128
    n_anchors: int = 6  # exact number of sample-B anchor days per customer
    # Exogenous events (interventions/treatments, not customer behaviour) are
    # declared by the DATA/schema at runtime, never hardcoded here. Default empty
    # (treat every event as customer behaviour — the safe, domain-free fallback);
    # a source declares its exogenous `source_table`s via `--set
    # exogenous_events=...`, resolved at runtime and recorded in the receipt.
    exogenous_events: tuple = ()
    # Explicit CLI overrides (`--set key=value`, repeatable), applied AFTER
    # derivation and recorded in the registry receipt.
    set_overrides: list = field(default_factory=list)
    final_task_weights: dict = field(default_factory=dict)  # recorded post-train
    final_loss_scales: dict = field(default_factory=dict)  # the EMA unit system
    final_bank_stats: dict = field(default_factory=dict)  # bank rank/lambda trail
    dim: int = EMBED_DIM
    # DEC-025: dual-velocity (K=2) — fast expert tracks token transitions,
    # slow expert accumulates behavioral trends; the donor concatenates both.
    # The v2.9.0 half-life experiment proved single-state trajectory is
    # structural (cos -0.30 at any half-life); the fix is architectural.
    n_experts: int = 2
    # v3.1.0 (DEC-027): low-pass intent filter on the slow expert — smooths the
    # content stream so the slow state's velocity no longer zigzags. Default on;
    # opt out with --set slow_intent_filter=false.
    slow_intent_filter: bool = False
    # v4.0 (DEC-029): macro shifts.
    # (1) unified wide selective SSM with a per-channel timescale spectrum,
    #     replacing the hand-split expert bank + intent filter.
    unified_ssm: bool = True
    # (2) differentiable Newton-Schulz ZCA at the donor boundary (isotropy by
    #     construction; gradients shape the consumed representation).
    zca: bool = True
    # (3) adaptive information bottleneck: a compression term with a
    #     self-tuned Lagrange multiplier (dual ascent on the batch rank).
    aib: bool = True
    aib_lr: float = 0.05
    aib_target_rank: float = 0.5  # target batch PR/dim the controller holds
    aib_beta_max: float = 5.0  # cap on the compression multiplier
    # v4.2 native self-governing mechanics (DEC-031):
    tau_mp: float = 0.70  # Marchenko-Pastur PR/dim floor the iso barrier targets
    mp_floor: float = 0.25  # fallback floor when no per-stream capacity is known
    traj_tau_mult: float = 1.0  # slow-band cutoff = tau_mult x median learned half-life
    # (separation of concerns: keeps the slow band free to be continuous)
    geom_coverage: float = 0.6  # per-stream: held-out PR must retain this
    # fraction of the stream's achievable whitened PR (from the receipt)
    iso_gamma: float = 8.0  # barrier sigmoid steepness (self-throttling)
    epochs: int = 3  # legacy (governor ignores); see max_steps
    max_steps: int = 0  # 0 = derived budget; >0 caps the governor (FAST iteration)
    budget_steps: int = 0  # 0 = derived (derive_budget); >0 = explicit governor cap, e.g. a
    # pre-registered dose (DEC-550 run 2). Recorded as a receipt override like every
    # other resolved field; convergence still stops early, this only moves the ceiling.
    # Governor patience in EVAL units. 0 = derived (a fraction of the eval budget).
    # A late-converging capability objective (e.g. `effect`) needs PATIENCE sized to the
    # SLOWEST objective, not the fastest — raise this so the governor does not save a
    # checkpoint before that objective has trained (DEC-173).
    train_patience: int = 0
    # DEC-658: iteration switch. True trains and STOPS — no products, no ledger, no outlets.
    # Measured: products/serving is 36% of a 40-step run (65 s of 183 s), so an iteration
    # loop that does not need served artifacts pays it for nothing. NEVER set for a run whose
    # numbers are cited: a receipt requires the products it certifies.
    skip_products: bool = False
    # DEC-676: per-type HAZARD objective — from the state at position t, predict the (log) time
    # until the next occurrence of each event type. The measured gap it targets: the learned
    # state decodes a full year of behaviour (R^2 0.997 for 365-day counts) but does NOT carry
    # "where in the cycle the customer is", so hand recency features carried the next-event win.
    # A hazard objective forces phase into the state. Off by default (checkpoint compatible).
    use_hazard: bool = False
    hazard_cap: int = 8  # at most this many types (the stream's own vocabulary, no field names)
    # DEC-654: Armijo cadence. 1 (default) = the historical per-step accept/revert test:
    # two extra no_grad forwards per optimizer step (loss0 before, loss1 after). k > 1 runs
    # the test every k-th step and accepts unconditionally on the others, amortising 2 of the
    # ~4 forward-equivalents. Recorded in the tag (protocol axis), so receipts never mix.
    armijo_every: int = 1
    # DEC-695: score the AUXILIARY losses on every Nth time position. Measured: the trunk
    # forward+backward is 162 ms of a 1070 ms step; the other ~908 ms is ~20 objectives each
    # doing logits/masks/CE over ALL 63k positions. Subsampling positions cuts that work
    # proportionally. 1 = every position (historical behaviour); 4 = a quarter of the work.
    # The next-event and dt losses keep every position (they are the primary signal).
    aux_stride: int = 1
    batch: int = 64
    lr: float = 3e-3
    mask_frac: float = 0.15
    contrast_tau: float = 0.1
    state_half_life_days: float = 30.0
    # Multi-objective control. Adaptive (uncertainty) weighting learns each
    # task's weight, so we can enable many objectives without hand-tuning and
    # with less gradient interference.
    # Task-balance mode (DEC-014): "dwa" = Dynamic Weight Average (scale-free,
    # learned from loss improvement rates — no hyperparameter tuning, works on
    # non-bounded geometric losses); "uncertainty" = Kendall log-var weights
    # (kept for likelihood-pure stacks; measured to s-runaway on geometric
    # losses); "equal" = plain sum. Weights are dynamic either way.
    weight_mode: str = "equal"  # FR v2.0: no dynamic re-weighting
    dwa_temp: float = 2.0  # DWA temperature (paper default; the ONLY knob)
    dwa_scale_free: bool = True  # divide each loss by its own EMA (DEC-018):
    # dimensionless contributions; without it sf consumed 94% of grad mass
    # Geometry guard (DEC-019): the closed-loop population geometry
    bank_size: int = 8192  # FIFO of recent projected states (0 = off)
    rank_target: float = 0.35  # bank eff-rank target (v4.3: push final readout to capacity)
    tau_eig: float = 0.05  # singular-value floor on the bank covariance
    #    (soft floor; the PRIMARY rank guard is now the log-det barrier)
    pcgrad: bool = True  # grouped PCGrad (DEC-020): geometry vs predictive
    donor_whiten: bool = True  # whitened readout at the donor boundary (legacy)
    isometric_boundary: bool = True  # v6 Stage1: per-sample orthogonal readout (kappa=1)
    bilinear_recurrence: bool = False  # v7: multiplicative state-input term (rank-preserving fix)
    # v7.1 (DEC-578, candidate 2): looped/weight-tied nonlinear block on the state —
    # F(z) = unitnorm(tanh(W z)) composed T times (T data-derived on a convergence tol).
    # A second trunk algebra: never ON together with bilinear_recurrence (guard in the model).
    looped_recurrence: bool = False
    # v7.1 (DEC-581, candidate 3): looped/weight-tied nonlinear block on the DRIVE —
    # F(z) = unitnorm(tanh(W z)) composed T times (T data-derived), applied to the affine
    # drive (1-decay)*bx; the state-side algebra stays affine (one scan, no fixed point).
    # A third trunk algebra value: at most one of the three may be ON (guard in the model).
    drive_looped_recurrence: bool = False
    # v6.1 (DEC-047): variance-preserving recurrence. A recurrent readout has no
    # intrinsic scale; over long horizons the drives accumulate and the readout
    # magnitude drifts (measured std ~50, max ~900), which made every linear head
    # ill-conditioned and untrainable (head 4x worse than a probe on its own
    # state). `readout_norm` RMS-normalizes the per-step readout (heads always see
    # unit-scale features); `input_norm` RMS-normalizes the token stream so the
    # accumulated drive cannot grow with horizon. Both are per-sample (no batch
    # statistics -> cannot fake rank). Structural invariants, not losses.
    readout_norm: bool = True  # RMSNorm on the SSM readout before heads
    input_norm: bool = True  # RMSNorm on the token stream (bounded drive)
    # v6.2 (DEC-048): direct token->readout skip (the SSM `D` term). The recurrent
    # state is a low-pass aggregate; the per-event transition (cart->purchase)
    # lives in the CURRENT token. A skip restores it to the readout so a linear
    # head can express the transition table (measured: state->next 0.37 vs
    # 1-gram 0.25). Identity-init, learnable, per-sample.
    readout_skip: bool = False  # (v8) purged hand-fed bypass
    # v8 magnitude-preserving readout: add a learned projection of the pre-norm
    # magnitude so heads can read RECENT-ACTIVITY (scale) despite RMSNorm. Off.
    readout_scale: bool = False
    # D: long-memory statistics pathway (EMA accumulator added to the readout).
    stats_pathway: bool = False
    # continuous-time dt-scaled decay (opt-in; must match the checkpoint)
    # AGENTS "principle-first defaults" (binding): the time default is the
    # continuous-time gated SSM (h_t = exp(-dt/tau) h_{t-1} + (1-exp(-dt/tau)) x_t);
    # a discrete-step spring would ignore elapsed time between events (DEC-419).
    continuous_time: bool = True
    # cumulative-accumulator measure pathway (hand-listed; default on).
    use_accumulator: bool = True
    # S1 ANCHORED COUNTER (inside the net): exact gated sums of RAW event quantities
    # (all fields), magnitude-preserving readout, co-evolving with the shape.
    use_counter: bool = False
    # S2: number of content-addressed registers for the counter (1 = S1; >1 = S2 routing).
    counter_registers: int = 1
    # Compact counter (mass axis): cumulative count + numeric fields + value/gap only,
    # NOT the high-cardinality one-hot attr/event columns (which explode the shape).
    counter_compact: bool = True
    # Moderate extension: add the stream's own EVENT-TYPE counts (n_et+1) to the compact
    # counter. This is the vocabulary axis WITHOUT the high-cardinality attribute one-hots.
    counter_event_types: bool = True
    # Value-aligned extension: per-event-type cumulative VALUE (one-hot(et) * value).
    counter_type_values: bool = False
    # Deterministic SCHEMA SUMMARY appended to the shape: global recency/span + generic
    # per-categorical-field DISTINCT COUNTS (the measure's variety/recency axes, no
    # high-cardinality one-hots). Operator-approved (DEC-233).
    schema_summary: bool = True
    # generic NUMERIC attribute fields to consume as raw scalars (the counter's raw
    # quantities + the model's numeric inputs). Discovered generically from the stream.
    numeric_fields: tuple = ()
    # Type inference is law-like, not thresholded: a field is NUMERIC iff EVERY
    # observed non-null value parses as a finite float; any non-numeric observation
    # means it is CATEGORICAL (fail safe). No fraction/sample literals.
    # The dominant extensive numeric field (max total |mass|), derived from the data.
    primary_numeric: str | None = None
    # DECISION-sufficiency (RL leg): declared RANDOMIZED action keys (JSON attribute keys on
    # the send/action events, e.g. `freq`, `hour`). When set, the encoder trains a generic
    # counterfactual/dose-response objective (`effect`) so `E` exposes the treatment
    # response (the per-customer mean reward per action level). Empty = objective off.
    effect_actions: tuple = ()
    # Head form for the `effect` objective (DEC-453): "mlp" is the DEC-172 two-layer head;
    # "bilinear" is the QTE form logit(s,a) = s.W[:,a] + b[a], which makes the arm CONTRAST
    # linear in the state — the quantity the frozen ridge probe on E actually scores (protocol D).
    # Default keeps every pre-D protocol byte-reproducible.
    effect_head: str = "mlp"
    # DEC-457 (protocol E): self-supervised SURVIVAL objective on the serving (faded-query)
    # path — "does the next event arrive within Δ_k" at data-derived horizons, fitted by a
    # linear head on the exact state serving reads. Pressure to make silence structure
    # LINEARLY readable (the frozen consumer is linear, DEC-407). Default off keeps every
    # pre-E protocol byte-reproducible.
    survival: bool = False
    # DEC-459 (protocol F): future-RATE objective on the NON-faded trunk — log1p future event
    # count, future primary-value sum and future per-type counts over W = 10 x median gap
    # (recency's anchor mirrored into the future). The ledger proves the rate is knowable
    # (x0 ledger-only 0.889); the contractive trunk drops it (brain 0.791) — this is the
    # pressure to put it back. Default off keeps every pre-F protocol byte-reproducible.
    rate: bool = False
    # DEC-465 (protocol H): ACTION-FIELD PROFILE objective. From the final trunk state, a
    # LINEAR head predicts the per-field normalized histogram of the window's own declared
    # action-field values (e.g. freq/hour/dow/channel/offer). DEC-464 measured that the
    # action-field histogram IS the generating structure of the decision traits (freq
    # histogram -> x0 R2 0.909, mode 0.916) while every non-action aggregate is a lookalike.
    # `action_profile_fields` declares WHICH schema fields to profile (empty = objective off:
    # a switch with no fields builds no head). Default off keeps every pre-H protocol
    # byte-reproducible.
    action_profile: bool = False
    action_profile_fields: tuple = ()

    # DEC-468 (protocol K): which tensor the profile head reads — "y" (the per-position
    # readout H/I/J used) or "h" (the final RECURRENT state that serving publishes as E).
    # Measured: y and h are different vectors and neither carries x0 in J (-0.02), while the
    # served E reads 0.791 — no protocol had ever pressured the served tensor.
    profile_state: str = "y"
    # DEC-472 (protocol M): serve the donor E from the state at the customer's last event,
    # BEFORE the idle fade to as_of. The fade bakes recency into every dimension (it is the
    # churn channel) but multiplies each customer by a different unknown scalar, destroying
    # magnitude traits (measured: x0 0.879 unfaded vs 0.803 faded; churn the reverse). The
    # faded state still drives customer_state; only the published embedding changes.
    serve_unfaded: bool = False
    # DEC-473 (protocol M2): publish the ledger's exact recency block (silence/tenure/span/
    # log-count) — the companion columns the table's own churn uses. Default off keeps every
    # pre-M2 artifact's ledger byte-reproducible. Part of the tag only when on.
    ledger_recency: bool = False
    # DEC-470 (protocol L): explicit multiplier on the profile task's term — the measured
    # pressure-magnitude lever (K's normal-weight CE could not out-vote 128 per-token terms).
    profile_weight: float = 1.0
    # DEC-467 (protocol J): loss form for the profile objective — "mse" (H/I) or "ce"
    # (per-field cross-entropy on the normalized histogram; strong gradients, DWA weight
    # comparable to the top tasks). "mse" stays the default so H and I are reproducible.
    profile_loss: str = "mse"
    # DEC-466 (protocol I): train the profile head on the SERVED embedding path
    # E = normalize(proj(state)) — the exact vector the judge and plugins consume — instead of
    # the raw trunk state. Measured on H: the trunk carries x0 at y->x0 0.878 while the served
    # E reads 0.790; proj+normalize is a lossy bottleneck NO objective head trains through.
    # Default off keeps protocol H byte-reproducible.
    profile_served: bool = False
    # exogenous ACTION fields to EXCLUDE from the generic measure (prevents the measure — and
    # hence `E` — from carrying the logged action, which would leak the treatment into the OPE).
    # Declared separately from `effect_actions` so the action's RESPONSE is still exposed.
    action_fields: tuple = ()
    # Declared action cadence (seconds). None -> the documented weekly fallback.
    action_period_seconds: float | None = None
    # Layer-B MEASURE pipeline: append a learned compression of the generic full-history
    # measure to the consumed embedding (the ~0.9 object). Fit at train, frozen at serve.
    use_measure: bool = False
    # Self-supervised shape distillation (v0.7): the learned shape readout predicts
    # the exhaustive generic measure for the same customer. This pressures the SHAPE
    # block to carry the value/order information instead of leaving it only in the
    # explicit measure block (shape-only U / full-E geometry frontier).
    distill_measure: bool = True
    # Layer-B measure compression width. 0 = FULL (all measure columns, lossless) — the
    # default, because a smaller PCA silently LOSES sufficiency (measured: U 0.65 at 64 dims
    # vs 0.88 full). A positive value is an explicit compression (minimality trade).
    measure_dim: int = 0
    # v6.9 (DEC-055): dedicated event-identity residual in the readout
    # z_t = RMSNorm(W_C H_t + skip(x_t) + W_e·emb(e_t) + W_ep·emb(e_{t-1})).
    # Adds a CLEAN, linearly-usable event path (the generic token skip mixes
    # emb(event) with brand/value/dt). No loss hack; SSM stays contractive.
    event_residual: bool = False
    # Categorical ATTRIBUTE fields to consume (discovered generically). 0 = derive
    # the OOV budget from the data (singletons cannot be learned -> OOV); a positive
    # value is an explicit, recorded override.
    attr_fields: tuple = ()
    max_attr_vocab: int = 0
    # Frontier sampler (DEC-017): multiplier on the geometry-family losses
    # (variance, rank, redundancy). 1.0 = the balanced point; >1 trades a bit
    # of predictive skill for state headroom — the explicit Pareto coordinate,
    # recorded in the registry so every point on the curve is a receipt.
    geometry_boost: float = 1.0
    # per-objective weight multipliers (name -> multiplier), applied on top of the task
    # balance. Lets the loop emphasize a key capability axis (e.g. `effect` = the RL leg's
    # decision-sufficiency objective) without changing the DWA machinery. Empty = all 1.0.
    objective_boost: dict = field(default_factory=dict)
    use_uncertainty_weighting: bool = True  # legacy flag (uncertainty mode)
    # Successor-feature phi: agnostic only — one discounted component per event
    # type plus value. No objective may name a business event (DEC-009). The
    # legacy purchase-named phi was deleted.
    sf_mode: str = "event_types"
    # Exact window targets (count/value over (t, t+h]) at horizons DERIVED
    # from within-customer gap quantiles (filled by resolve_cfm; `--set` can
    # override and it wins over derivation, recorded as an override).
    agg_horizons_days: list = field(default_factory=list)
    # FR v2.0 (DEC-044): the SOFT loss-invariants (redundancy/decorr/variance/
    # rank/spectrum/volume/iso/trajectory/commutation/ortho) are REMOVED from the
    # objective — invariants must be structural (the bilinear recurrence), not
    # soft penalties (they stiffened the landscape: L~2e6 -> lr collapse). Only
    # predictive self-supervised objectives remain; rank is enforced in the update.
    objectives: tuple = (
        "next",
        "entity",
        "dt",
        "value",
        "mask",
        "contrast",
        "occur",
        "order",
        "jepa",
        "sf",
        "query",
        "agg",
    )
    # kept as the (deprecated) soft-invariant family for reference / opt-in
    seed: int = 0
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    # A3: autocast dtype. bf16 (default) has fp32 range -> no loss scaling, fewer Armijo
    # reverts than fp16; set "fp16" on hardware where fp16 is materially faster.
    amp_dtype: str = "bf16"
    # --- GPU memory budget (DEC-423), enforced by `looking_glass/gpu_budget.py` -------
    # The GB10 pool is unified and shared with the resident LLM server, whose reservation
    # is static (it does NOT shrink when idle) and must not be displaced. The trainer
    # takes what is left after the server and after the system floor — derived at launch,
    # never assumed. Over-allocating here is not slow, it is fatal to the machine
    # (measured: 3x driver `NV_ERR_NO_MEMORY` hard crashes).
    gpu_mem_limit_gb: float = 0.0  # 0 = DERIVE from MemAvailable - floor; >0 = operator override
    gpu_system_floor_gb: float = (
        16.0  # operator-set 2026-10-29 (~8 GB then), raised to 16 GB 2026-12-01 (DEC-765):
        # the host needs 16 GB (DEC-682's freeze post-mortem: an 8 GB floor let a job run
        # until MemAvailable hit 2-4 GB and the desktop froze); the GPU seatbelt must leave
        # the same room on the unified pool the host floor protects.
    )
    # Device memory the process holds OUTSIDE the capped allocator (CUDA context + cuBLAS /
    # cuDNN / Triton workspaces), so it must come out of the budget too. principle-ok:
    # documented conservative fallback, now measured twice on the production step loop
    # (2026-10-29): (MemAvailable at the re-base) − (allocator peak) − (MemAvailable at the
    # train peak) = 0.31 GB, and the one historical breach was 0.3 GB over a 21.1 GB cap.
    # 0.5 GB is the next round unit above the worst measurement, which leaves ~0.5 GB more of
    # the pool for the step loop — the difference between fitting and refusing. The hard
    # stop is not this number: `scripts/gpu_watchdog.py` SIGTERMs at the system floor.
    gpu_reserve_gb: float = 0.5
    # Activation checkpointing (DEC-423): recompute the MultiScaleSSM scan in backward instead
    # of holding its activations. The attribute CE over [B,T,F,V] logits is the dominant
    # activation, and on a unified-memory box held activations are taken from the same pool the
    # resident LLM server uses — a peak that fits on a free GPU can crash the machine here.
    # Default OFF: it changes no value, but it does trade ~30% step time for headroom, so it is
    # a measured choice recorded in the registry, not a default.
    grad_checkpoint: bool = False
    # B5: multi-token prediction horizon k (opt-in via objectives+="mtp"). 0 = off.
    mtp_k: int = 4
    # DEC-613 (branch looped-transformer): the trunk axis. "ssm" (default) is the
    # existing selective multi-scale SSM — the tag signature is byte-identical to
    # pre-DEC-613 when the trunk stays "ssm". "looped_gpt" is the Dory-style looped
    # (latent-recurrent) GPT trunk: a DIFFERENT dynamics behind the same forward
    # contract, so it is a protocol axis in its own right (its own tag, its own
    # checkpoint; it never warm-starts an SSM trunk and vice versa).
    trunk: str = "ssm"
    # DEC-613: the loop count L of the looped trunk (the Dory elastic range 1..4,
    # default 2 — most of Dory's accuracy gain is in loop 2). Part of the tag.
    n_loops: int = 2

    @property
    def tag(self) -> str:
        # Artifact identity: the data revision alone is NOT enough — two runs with
        # different training samples (e.g. 400 vs 2000) otherwise share a tag. DEC-448
        # extends the same argument to the whole resolved protocol: batch changes the
        # gradient noise, objectives change what the weights are — an artifact trained
        # under a different protocol must not carry the same name (DEC-445 measured two
        # protocols shipping as `0.11.0r469048`). Derived from the resolved config, so
        # the name is a function of the protocol, not a label a human types.
        import hashlib

        base = f"{self.version}r{self.revision}"
        n = getattr(self, "sample_a_customers", None)
        if n:
            base += f"s{int(n)}"
        obj = ",".join(str(o) for o in (getattr(self, "objectives", ()) or ()))
        eff = ",".join(str(e) for e in (getattr(self, "effect_actions", ()) or ()))
        if eff:
            # The head form is a protocol axis ONLY when the head exists (DEC-453); with the
            # objective off it changes nothing, so the effect-off protocols' shared tag holds.
            eff += f"|h{str(getattr(self, 'effect_head', 'mlp'))}"
        prof = ""
        if getattr(self, "action_profile_fields", ()):
            # DEC-465/466: the profiled FIELDS and the head's INPUT SPACE are protocol axes —
            # two runs differing in either train different weights and must not share a tag.
            prof = "|p" + ",".join(str(f) for f in self.action_profile_fields)
            if getattr(self, "profile_served", False):
                prof += "|served"
            prof += f"|l{str(getattr(self, 'profile_loss', 'mse'))}"
            prof += f"|st{str(getattr(self, 'profile_state', 'y'))}"
            prof += f"|w{float(getattr(self, 'profile_weight', 1.0)):.3g}"
        sig_extra = ""
        if getattr(self, "serve_unfaded", False):
            # DEC-472: the published embedding's definition is part of the artifact identity.
            sig_extra = "|unfaded"
        if getattr(self, "ledger_recency", False):
            # DEC-473: the ledger's part list is part of the artifact identity too.
            sig_extra += "|lr"
        if getattr(self, "use_counter", False):
            # DEC-508: the counter is a content/architecture axis; its flags change the
            # trained weights and the served readout, so they are part of the identity.
            sig_extra += f"|c{int(getattr(self, 'counter_registers', 1))}"
            if getattr(self, "counter_compact", False):
                sig_extra += "|cc"
            if getattr(self, "counter_event_types", False):
                sig_extra += "|ce"
            if getattr(self, "counter_type_values", False):
                sig_extra += "|cv"
        if getattr(self, "bilinear_recurrence", False):
            # DEC-577: the trunk's algebra is a protocol axis — the bilinear state-input term
            # trains different weights (W_nl + beta), so the two algebras must not share a name
            # (DEC-445/448). OFF leaves the signature byte-identical: cfm_v2k's tag is stable.
            sig_extra += "|bl"
        if getattr(self, "looped_recurrence", False):
            # DEC-578: the looped block is a second trunk algebra — it trains different
            # weights (W_nl2 + beta2), so the algebras must not share a name (DEC-445/448).
            # OFF leaves the signature byte-identical: cfm_v2k's tag is stable.
            sig_extra += "|lp"
        if getattr(self, "drive_looped_recurrence", False):
            # DEC-581: the drive-side looped block is a third trunk algebra — it trains
            # different weights (W_nl3 + beta3), so the algebras must not share a name
            # (DEC-445/448). OFF leaves the signature byte-identical: cfm_v2k's tag is stable.
            sig_extra += "|dl"
        if getattr(self, "trunk", "ssm") == "looped_gpt":
            # DEC-613: the looped GPT trunk is a fourth trunk algebra — attention +
            # latent loops train different weights, and the loop count L is the elastic
            # knob, so BOTH go into the identity (|lg1, |lg2, |lg4 are distinct protocols;
            # an SSM trunk's tag stays byte-identical: the default "ssm" adds nothing).
            sig_extra += f"|lg{int(getattr(self, 'n_loops', 2))}"
        if int(getattr(self, "armijo_every", 1) or 1) > 1:
            sig_extra += f"|aj{int(self.armijo_every)}"
        sig = hashlib.sha256(f"{obj}|{eff}{prof}{sig_extra}".encode()).hexdigest()[:8]
        return (
            f"{base}-b{int(self.batch)}d{int(self.dim)}e{int(self.epochs)}"
            f"lr{float(self.lr):.0e}o{sig}"
        )


def sample_a(n_customers: int, n_anchors: int, **kw):
    """The ONLY knobs for the encoder's training sample. Everything else
    (seq_len, dim, batch, budget) is hardware-bounded and predictable, so
    runtime scales ~linearly with n_customers (anchors affect embedding gen)."""
    return CFMConfig(sample_customers=n_customers, n_anchors=n_anchors, **kw)


def _h(key: str, seed: int) -> int:
    return int(hashlib.md5(f"{seed}:{key}".encode()).hexdigest(), 16)


def monthly_split_seed(base_seed: int, as_of: str) -> int:
    """Monthly re-randomization of the sample-A/B membership.

    The split seed is derived from (base_seed, calendar month of as_of), so it
    rotates every month and is fully reproducible: same month -> same split,
    next month -> a new disjoint A/B assignment. Anchors follow the same seed
    (`_random_anchor_epochs`), so both member lists and anchor dates refresh
    on each monthly encoder rebuild.
    """
    d = datetime.fromisoformat(str(as_of))
    return int(hashlib.md5(f"{base_seed}:{d.year:04d}-{d.month:02d}".encode()).hexdigest()[:12], 16)


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def as_of_epoch(s) -> float:
    """Day-boundary helper for as_of DATES: naive ISO dates are UTC midnight —
    the same interpretation as the point-in-time stream cut (_cut_as_of), so
    the encoder cut, the daily job window, and inference lookups share ONE
    boundary (no local-timezone skew). Aware datetimes pass through."""
    from datetime import datetime, timezone

    d = datetime.fromisoformat(str(s))
    if d.tzinfo is None:
        return d.replace(tzinfo=timezone.utc).timestamp()
    return d.timestamp()


def _to_epoch(s) -> float:
    """Parse an ISO timestamp to a Unix epoch (seconds). Naive datetimes are
    interpreted as UTC — matching Polars' ``str.to_datetime(..., time_zone="UTC")``
    used in ``build_sequences`` — so inference and training see identical
    ``dt``/``tod`` values (no local-timezone skew). Aware datetimes pass through.
    """
    from datetime import datetime, timezone

    dt = datetime.fromisoformat(str(s))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _seed_everything(seed: int) -> None:
    """Reproducibility: seed all RNGs and force deterministic kernels so the
    same version gives the same battery number (doctrine: identity = behavior)."""
    import random

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def _expert_biases(K, gap_days):
    """Dual-velocity init (DEC-025): spread expert delta_biases log-uniformly
    so the K experts START at different timescales (fast first, slow last)
    instead of from the same point (which makes them redundant). The learned
    W_delta adapts; the init breaks the symmetry. gap_days = median gap
    (the typical event cadence, used to center the spread)."""
    if K <= 1:
        return [0.0]
    # log-uniform spread from -1.5 (slow) to +1.5 (fast) around 0
    lo, hi = -1.5, 1.5
    return [lo + (hi - lo) * i / max(K - 1, 1) for i in range(K)]
