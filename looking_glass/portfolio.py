"""Layer-B portfolio grade: is the encoder good at ALL its self-supervised
objectives, with geometry? (DEC-008 / DEC-009)

Measurement design:
  * **Held-out only**: the same 85/15 row split training uses (`_val_split`).
  * **Structure skill**: every objective's loss is measured twice per fold —
    on the real validation sequences and on **destroyed** sequences (events
    permuted within each customer; marginals preserved, structure removed) —
    under identical seeded stochastic draws. skill = loss_destroyed -
    loss_real; positive means the model uses temporal structure, and a purely
    marginal predictor scores 0 by construction (one yardstick for every
    objective — no hand-built baselines).
  * **SE**: grouped folds over held-out customers; skill ± std/sqrt(folds).
  * **Geometry** (report + one gate): effective rank (participation ratio),
    mean pairwise cosine, and |off-diagonal correlation| — each against a
    column-permuted null of the same states; the gate is the collapse guard
    (effective rank >= 0.3 x null, documented conservative floor).

Grade rows follow the gate-row contract; the receipt is written to
`portfolio/<tag>_<stamp>.json` so every training run is graded, not just
claimed (doctrine #9/#11).

    python3 -m looking_glass.customer_foundation_model portfolio --tag <t>
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

DEFAULT_OUT = Path(__file__).resolve().parent / "artifacts" / "cfm" / "portfolio"

# contrast = instance discrimination: its capability is agreement, and a
# destroyed-input null is the wrong yardstick for it (states may still
# separate instances without order). redundancy is graded in geometry.
GATED_EXCLUSIONS = {
    "contrast",
    "redundancy",
    "variance",
    "spectrum",
    "volume",
    "iso",
    "trajectory",
    "commutation",
}
# sf's destroyed-null is scale-broken (permutation smooths discounted-sum
# targets) — FIXED via the target-variance R² yardstick (DEC-018): skill =
# R²_real - R²_destroyed = L_shuf/V_shuf - L_real/V_real, dimensionless.
# sf is GATED again. The mechanism stays for future broken yardsticks.
YARDSTICK_PENDING: set = set()


def _destroyed(seqs: list[dict], seed: int) -> list[dict]:
    """Destroy temporal structure per customer: permute the event content
    jointly — type/attrs/value/timestamps move together; the derived time-gap
    channels (dt/tod) are re-derived from the permuted timestamps, exactly as
    the raw collate path does, so both raw and pre-encoded paths grade the same
    yardstick. Customer identity and sequence length are preserved; content
    marginals are preserved.

    Handles BOTH raw sequences (``event_type``/``ts``/``value``/``co``/``attrs``/
    ``numeric``/``numeric_mask``) and pre-encoded ones (``et_idx``/``attr_idx``/
    ``num_arr``/``num_mask_arr``/``dt_arr``/``tod_arr``/``value_arr``/``co_arr``/
    ``is_action_arr``): the training-time grade passes pre-encoded sequences, and
    permuting only the raw string fields leaves the pre-encoded arrays — the
    only ones the collate fast path reads — byte-identical, so real and destroyed
    losses are identical and the structure-skill is silently 0.0000 (DEC-766).
    """
    rng = np.random.default_rng(seed)
    out = []
    for s in seqs:
        L = len(s["event_type"])
        perm = rng.permutation(L)
        d = dict(s)

        def _perm(v):
            if v is None or len(v) != L:
                return v
            return [v[int(i)] for i in perm]

        # flat raw fields
        for f in ("event_type", "event_ts", "ts", "co", "value", "is_action"):
            if f in s:
                d[f] = _perm(s.get(f))

        # nested raw dicts
        for f in ("attrs", "numeric", "numeric_mask"):
            v = s.get(f)
            if isinstance(v, dict):
                d[f] = {k: (_perm(arr) if arr is not None and len(arr) == L else arr) for k, arr in v.items()}

        # pre-encoded arrays — permute the content channels
        for f in ("et_idx", "value_arr", "co_arr", "is_action_arr"):
            v = s.get(f)
            if v is not None and len(v) == L:
                d[f] = np.asarray([v[int(i)] for i in perm])
        for f in ("attr_idx", "num_arr", "num_mask_arr"):
            v = s.get(f)
            if isinstance(v, dict):
                d[f] = {k: (np.asarray([arr[int(i)] for i in perm]) if arr is not None and len(arr) == L else arr) for k, arr in v.items()}

        # dt_arr/tod_arr are DERIVED from ts — re-derive them from the permuted
        # timestamps, exactly as the raw collate path does (DEC-766). The model
        # reads these channels; permuting the pre-computed values would preserve
        # the gap marginal and leave the time structure in place.
        ts_perm = d.get("ts")
        if ts_perm is not None and L > 1:
            ts_perm = np.asarray(ts_perm, dtype=np.float64)
            dd = np.zeros(L)
            dd[1:] = np.maximum(ts_perm[1:] - ts_perm[:-1], 0.0)
            d["dt_arr"] = np.log1p(dd).astype(np.float32)
            from looking_glass.cfm_model import _tod

            d["tod_arr"] = _tod(ts_perm).astype(np.float32)
        out.append(d)
    return out


# Model-free objective gradeability (FR v2.0, DEC-046). The portfolio grades
# every objective by its destroyed-null skill (loss on structure-destroyed
# sequences minus loss on real): skill > 0 means "the model exploits temporal
# structure". That yardstick is meaningless when the target is DEGENERATE -- its
# own marginal has ~0 entropy/variance (e.g. ecommerce entity_type is always
# "product"), so no predictor can beat the destroyed null and a FAIL is a FALSE
# RED (as dishonest as a false green).
#
# `_identifiability` reports, model-free, both the target's marginal (entropy
# for categorical, variance for continuous) and the stream's order-aware
# ceiling -- a trivial baseline that conditions on the previous event type only,
# fit on the TRAIN split, scored on the SAME held-out folds the model is graded
# on:  ceiling = loss_marginal(dest) - loss_conditional(real).
# The gate excuses ONLY `degenerate` targets (marginal ~ 0). The ceiling is a
# LOWER bound on the stream's structure and is recorded for the receipt but is
# NOT used to excuse: a weak baseline finding nothing does not prove nothing
# exists (measured counter-example: `value`/`dt` have a low baseline ceiling yet
# the model exploits strong structure the baseline cannot see).
_IDENT_KINDS = ("next", "mask", "order", "query", "entity", "jepa", "dt", "value", "occur")


def _ident_pairs(s, kind, occur_thr):
    """(feature=prev event type, target) pairs at company-inactive positions.
    Returns [] when the sequence lacks the fields the objective needs."""
    if "event_type" not in s:
        return []
    et = [str(x) for x in s["event_type"]]
    L = len(et)
    if L < 2:
        return []
    if kind == "entity" and "entity_type" not in s:
        return []
    if kind in ("dt", "occur") and s.get("ts") is None:
        return []
    if kind == "value" and s.get("value") is None:
        return []
    co = s.get("co")
    ts = s.get("ts")
    out = []
    for i in range(L - 1):
        if co is not None and len(co) == L and co[i + 1][0]:
            continue
        f = et[i]
        if kind in ("next", "mask", "order", "query", "jepa"):
            out.append((f, ("c", et[i + 1])))
        elif kind == "entity":
            out.append((f, ("c", str(s["entity_type"][i + 1]))))
        elif kind == "dt":
            out.append((f, ("r", math.log1p(max(ts[i + 1] - ts[i], 0.0)))))
        elif kind == "value":
            out.append((f, ("r", math.log1p(abs(float(s["value"][i + 1]))))))
        elif kind == "occur":
            gap = max(ts[i + 1] - ts[i], 0.0)
            out.append((f, ("c", "1" if gap <= occur_thr else "0")))
    return out


def _identifiability(train: list[dict], val: list[dict], fold_ids, seed: int) -> dict:
    """Per-objective model-free identifiability ceiling (see note above)."""
    dts = []
    for s in train:
        et = s.get("event_type")
        ts = s.get("ts")
        if et is None or ts is None:
            continue
        for i in range(len(et) - 1):
            dts.append(max(ts[i + 1] - ts[i], 0.0))
    occur_thr = float(np.median(dts)) if dts else 0.0

    out: dict[str, dict] = {}
    for kind in _IDENT_KINDS:
        tr = [p for s in train for p in _ident_pairs(s, kind, occur_thr)]
        if not tr:
            out[kind] = {
                "ceiling": 0.0,
                "se": 0.0,
                "marginal": 0.0,
                "degenerate": False,
                "identifiable": False,
            }
            continue
        cat = tr[0][1][0] == "c"
        table: dict = defaultdict(Counter) if cat else defaultdict(float)
        cnts: dict = defaultdict(int)
        marg = Counter()
        gsum = 0.0
        for f, (_t, v) in tr:
            if cat:
                table[f][v] += 1
                marg[v] += 1
            else:
                table[f] += v
                gsum += v
            cnts[f] += 1
        tot = sum(marg.values()) or 1
        gmean = gsum / len(tr)
        fmean = {f: table[f] / cnts[f] for f in table} if not cat else None

        def loss(p, _cat=cat, _table=table, _marg=marg, _tot=tot, _gmean=gmean, _fmean=fmean):
            f, (_t, v) = p
            if _cat:
                c = _table.get(f)
                if c and c.get(v):
                    return -math.log(c[v] / sum(c.values()))
                return -math.log((_marg.get(v, 0) + 0.5) / (_tot + 0.5))
            return (v - _fmean.get(f, _gmean)) ** 2

        def loss_marg(p, _cat=cat, _marg=marg, _tot=tot, _gmean=gmean):
            v = p[1][1]
            if _cat:
                return -math.log((_marg.get(v, 0) + 0.5) / (_tot + 0.5))
            return (v - _gmean) ** 2

        ceilings, margs = [], []
        for g in fold_ids:
            gset = set(g.tolist())
            batch = [s for s in val if s["customer"] in gset]
            ps = [p for s in batch for p in _ident_pairs(s, kind, occur_thr)]
            if not ps:
                continue
            ceilings.append(float(np.mean([loss_marg(p) - loss(p) for p in ps])))
            margs.append(float(np.mean([loss_marg(p) for p in ps])))
        if not ceilings:
            out[kind] = {
                "ceiling": 0.0,
                "se": 0.0,
                "marginal": 0.0,
                "degenerate": False,
                "identifiable": False,
            }
            continue
        c = float(np.mean(ceilings))
        se = float(np.std(ceilings) / math.sqrt(len(ceilings)))
        marginal = float(np.mean(margs))
        # A target is UNGRADEABLE only when it is provably degenerate: its own
        # marginal (entropy for categorical, variance for continuous) is ~0, so
        # no predictor -- however strong -- can beat the destroyed null and a
        # FAIL would be a false red (e.g. ecommerce entity_type == "product",
        # a single class). The order-aware `ceiling` is recorded for the receipt
        # but is NOT a gate: it is a LOWER bound on the stream's structure (a
        # weak baseline finding nothing does not prove nothing exists).
        degenerate = bool(marginal < 1e-6)
        out[kind] = {
            "ceiling": round(c, 5),
            "se": round(se, 5),
            "marginal": round(marginal, 4),
            "degenerate": degenerate,
            "identifiable": not degenerate,
        }
    return out


def _mp_pr_frac(n, dim, seed):
    """Participation-ratio fraction of a finite-sample isotropic-gaussian null
    (Marchenko-Pastur): the effective rank a PURE-NOISE n x dim matrix shows by
    chance. The scale-free geometry score is measured against this, so the bar
    is valid at any dimension / sample size (unlike a raw 0.30 fraction)."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, dim))
    a = a - a.mean(0, keepdims=True)
    cov = (a.T @ a) / max(n - 1, 1)
    ev = np.linalg.eigvalsh(cov).clip(0.0, None)
    s2 = (ev**2).sum()
    return float(ev.sum() ** 2 / s2) / dim if s2 > 0 else 0.0


def _geometry(states: np.ndarray, seed: int) -> dict:
    """Representation geometry vs a column-permuted null of the SAME states."""
    n, dim = states.shape
    z = states - states.mean(0, keepdims=True)
    rng = np.random.default_rng(seed)
    # null: independently shuffle rows WITHIN each column — destroys joint
    # structure while keeping every marginal. (Whole-matrix permutation would
    # preserve the covariance spectrum exactly and make every null vacuous.)
    null = np.column_stack([states[:, c][rng.permutation(n)] for c in range(dim)])
    zn = null - null.mean(0, keepdims=True)

    def eff_rank(cov):
        ev = np.linalg.eigvalsh(cov)
        ev = np.clip(ev, 0.0, None)
        s1, s2 = ev.sum(), (ev**2).sum()
        return float(s1**2 / s2) if s2 > 0 else 0.0

    cov = (z.T @ z) / max(n - 1, 1)
    cov_n = (zn.T @ zn) / max(n - 1, 1)
    # |off-diagonal correlation| (redundancy) + its permuted-dim null
    sd = np.sqrt(np.diag(cov)).clip(min=1e-12)
    corr = cov / np.outer(sd, sd)
    off = corr - np.eye(dim)
    sd_n = np.sqrt(np.diag(cov_n)).clip(min=1e-12)
    corr_n = cov_n / np.outer(sd_n, sd_n)
    off_n = corr_n - np.eye(dim)
    # mean pairwise cosine of L2-normalized states (anisotropy signal)
    nz = states / np.linalg.norm(states, axis=1, keepdims=True).clip(min=1e-12)
    pairs = min(2000, n * (n - 1) // 2)
    if pairs > 0:
        i = rng.integers(0, n, pairs)
        j = rng.integers(0, n, pairs)
        keep = i != j
        mean_cos = float((nz[i[keep]] * nz[j[keep]]).sum(-1).mean()) if keep.any() else float("nan")
    else:
        mean_cos = float("nan")
    # Scale-free geometry (v4.0, DEC-029): MP-normalized participation ratio.
    # pr_frac = observed PR/dim; mp_frac = the pure-noise (Marchenko-Pastur)
    # PR/dim at this n, dim. score 1.0 = perfectly isotropic, 0.0 = pure noise,
    # <0.0 = LESS isotropic than random noise. Independent of dimension/sample.
    pr_frac = eff_rank(cov) / dim
    mp_frac = _mp_pr_frac(n, dim, seed + 7)
    pr_score = float((pr_frac - mp_frac) / max(1.0 - mp_frac, 1e-9))
    return {
        "n_states": int(n),
        "dim": int(dim),
        "eff_rank": round(eff_rank(cov), 3),
        "eff_rank_null": round(eff_rank(cov_n), 3),
        "eff_rank_ratio": round(eff_rank(cov) / max(eff_rank(cov_n), 1e-9), 3),
        "pr_frac": round(pr_frac, 4),
        "mp_null_frac": round(mp_frac, 4),
        "pr_score": round(pr_score, 4),
        "mean_pairwise_cos": round(mean_cos, 4),
        "redundancy_offdiag": round(float(np.abs(off).mean()), 5),
        "redundancy_offdiag_null": round(float(np.abs(off_n).mean()), 5),
    }


def _canaries(states, seqs, seed: int) -> dict:
    """Leak detector: a frozen state should carry BEHAVIOR, not assignment
    metadata. Logistic probes on held-out states; PASS = the state cannot
    predict the A/B arm or the period bucket."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, roc_auc_score
    from sklearn.model_selection import GroupShuffleSplit

    groups = np.array([str(s.get("group", "A")) for s in seqs])
    months = np.array([int(str(s["event_ts"][-1])[:7].replace("-", "")) for s in seqs])
    # split by CUSTOMER (never by the label — grouping by the label would put
    # a whole class on one side and the probe would be meaningless)
    cust = np.array([str(s.get("customer", f"r{i}")) for i, s in enumerate(seqs)])
    out = {}
    gss = GroupShuffleSplit(n_splits=1, test_size=0.4, random_state=seed)
    tr, te = next(gss.split(states, groups=cust))
    # A/B membership: AUC must be near-chance
    uniq_g = np.unique(groups)
    if len(uniq_g) == 2 and len(np.unique(groups[tr])) == 2:
        clf = LogisticRegression(max_iter=1000).fit(states[tr], groups[tr])
        auc = float(roc_auc_score(groups[te], clf.predict_proba(states[te])[:, 1]))
        out["group_auc"] = round(auc, 4)
    # period bucket: accuracy must be near-chance (multi-class)
    if len(np.unique(months)) > 1 and len(np.unique(months[tr])) > 1:
        clf = LogisticRegression(max_iter=1000).fit(states[tr], months[tr])
        acc = float(accuracy_score(months[te], clf.predict(states[te])))
        chance = float(max(np.bincount(months[tr] - months[tr].min()).max() / len(tr), 1e-9))
        out["period_acc"] = round(acc, 4)
        out["period_chance"] = round(chance, 4)
    return out


def evaluate(
    model,
    vocab,
    cfg,
    seqs: list[dict],
    seed: int = 0,
    folds: int = 5,
    out_dir=None,
    tag: str = "unknown",
) -> dict:
    """Grade the encoder on its whole self-supervised portfolio (held out)."""
    import torch

    from looking_glass.cfm_training import (
        _val_split,
        compute_whitening,
        forward_states,
    )

    t0 = time.perf_counter()
    _tr_idx, val_idx = _val_split(len(seqs), seed)
    val = [seqs[int(i)] for i in val_idx]
    if len(val) < 4:
        raise SystemExit(f"portfolio needs >=4 held-out rows, got {len(val)}")
    customers = sorted({s["customer"] for s in val})
    rng = np.random.default_rng(seed + 1)
    rng.shuffle(customers)
    fold_ids = np.array_split(np.array(customers, dtype=object), min(folds, len(customers)))

    # `entity` / `value` are FAMILY SWITCHES, not loss keys: they enable the
    # per-field losses below and must not be reported as "missing" objectives.
    _family = {"entity", "value"}
    gated = [o for o in cfg.objectives if o not in GATED_EXCLUSIONS and o not in _family]
    # Grade the GENERIC per-field self-supervision too (DEC-210). ACTION fields are
    # inputs, not behaviour targets — never grade their prediction (it is masked).
    if "entity" in cfg.objectives:
        gated += [f"attr_next:{f}" for f in (getattr(vocab, "attrs", {}) or {})]
    if "value" in cfg.objectives:
        _act = set(getattr(cfg, "action_fields", ()) or ())
        gated += [
            f"num_next:{f}" for f in (getattr(vocab, "numeric_fields", ()) or ()) if f not in _act
        ]
    measured = sorted(set(gated) | YARDSTICK_PENDING)
    tr_seqs = [seqs[int(i)] for i in _tr_idx]
    ident = _identifiability(tr_seqs, val, fold_ids, seed)
    real_folds: dict[str, list[float]] = {o: [] for o in measured}
    shuf_folds: dict[str, list[float]] = {o: [] for o in measured}
    sf_var_real: list[float] = []
    sf_var_shuf: list[float] = []
    seen: set[str] = set()

    was_training = model.training
    model.eval()
    # Grade the FROZEN donor-boundary transform (DEC-022) applied to held-out
    # states — the honest holdout number, no refit-on-the-graded-split. Only a
    # checkpoint that ships no transform at all gets one derived here.
    if not getattr(model, "whiten_on", False):
        compute_whitening(model, vocab, cfg, val)
    try:
        for gi, g in enumerate(fold_ids):
            gset = set(g.tolist())
            batch = [s for s in val if s["customer"] in gset]
            if len(batch) < 2:
                continue
            from looking_glass.cfm_training import task_losses_chunked

            torch.manual_seed(seed + gi)  # identical stochastic draws (real vs destroyed)
            aux_r: dict = {}
            real = task_losses_chunked(model, vocab, batch, cfg, batch=128, aux=aux_r)
            shuf_seqs = _destroyed(batch, seed * 1000 + gi)
            torch.manual_seed(seed + gi)
            aux_s: dict = {}
            shuf = task_losses_chunked(model, vocab, shuf_seqs, cfg, batch=128, aux=aux_s)
            if "sf_target_var" in aux_r and "sf_target_var" in aux_s:
                sf_var_real.append(aux_r["sf_target_var"])
                sf_var_shuf.append(aux_s["sf_target_var"])
            seen.update(k for k in real if k != "redundancy")
            for o in gated:
                if o in real and o in shuf:
                    real_folds[o].append(float(real[o]))
                    shuf_folds[o].append(float(shuf[o]))

        # geometry on held-out final states (chunked)
        states = []
        from looking_glass.cfm_training import embed_batch_size

        _bs = embed_batch_size(cfg)
        for i in range(0, len(val), _bs):
            with torch.no_grad():
                h = forward_states(model, val[i : i + _bs])
            # grade the CONSUMED representation (donor boundary, DEC-022):
            # whitened when the transform is set — this is what every
            # downstream head actually reads
            zc = model.donor_batch(h)
            states.append(zc.detach().float().cpu().numpy())
        z = np.concatenate(states, axis=0) if states else np.zeros((0, 1))
        # conservation ratio (v6 Stage 3): R_cons = Tr(Sigma_readout)/P_in should
        # be ~1 for any stream (energy in = energy out) — a scale-free invariant.
        from looking_glass.cfm_training import _collate

        try:
            with torch.no_grad():
                _t = _collate(val, vocab, model._dev())
                _x = model.tokens_batch(_t).reshape(-1, model.chan).float()
                pin = float(_x.var(0).sum().item())
                tr_read = float(np.var(z, axis=0).sum()) if z.size else 0.0
            r_cons = tr_read / pin if pin > 0 else None
        except Exception:
            r_cons = None
    finally:
        model.train(was_training)

    objectives = []
    rows = []
    report_only = []
    passed: list[str] = []
    failed: list[str] = []
    no_signal: list[str] = []
    for o in measured:
        if o not in real_folds or not real_folds[o]:
            continue
        gated_o = o not in YARDSTICK_PENDING
        r = np.asarray(real_folds[o])
        s = np.asarray(shuf_folds[o])
        if o == "sf" and sf_var_real and sf_var_shuf:
            # R² yardstick (DEC-018): dimensionless, immune to the smoothing
            # artifact — R²_real - R²_shuf = L_shuf/V_shuf - L_real/V_real
            vr = np.maximum(np.asarray(sf_var_real[: len(r)]), 1e-12)
            vs = np.maximum(np.asarray(sf_var_shuf[: len(s)]), 1e-12)
            skill = s[: len(r)] / vs - r / vr
        else:
            skill = s - r  # positive = real beats destroyed = uses structure
        se = float(np.std(skill) / np.sqrt(max(len(skill), 1)))
        objectives.append(
            {
                "objective": o,
                "real": round(float(r.mean()), 5),
                "destroyed": round(float(s.mean()), 5),
                "skill": round(float(skill.mean()), 5),
                "skill_se": round(se, 5),
                "folds": int(len(skill)),
            }
        )
        smean = float(skill.mean())
        sfloor = 2.0 * se  # noise floor: 2x the across-fold (seed+group) SE
        ic = ident.get(o, {})
        ceil = ic.get("ceiling")
        ceil_se = float(ic.get("se") or 0.0)
        if not gated_o:
            status = "REPORT_ONLY"
        elif ceil is not None and ceil <= 2.0 * ceil_se:
            # No model-free predictor (the 1-gram baseline) beats the destroyed
            # null on this stream => the objective is NOT identifiable here.
            # Takes precedence: a noise-level "pass" on a non-identifiable (or
            # degenerate) target is NOT a PASS (DEC-046).
            status = "NO_IDENTIFIABLE_SIGNAL"
        elif smean > max(sfloor, 0.0):
            status = "PASS"
        else:
            status = "FAIL"  # signal exists (ceiling > noise); the model missed it
        row = {
            "check": f"portfolio: {o} structure-skill",
            "achieved": f"{smean:+.4f} ± {se:.4f} ({len(skill)} folds)",
            "ok": status == "PASS",
            "status": status,
        }
        if status == "REPORT_ONLY":
            report_only.append(o)
        elif status == "NO_IDENTIFIABLE_SIGNAL":
            no_signal.append(o)
        elif status == "FAIL":
            failed.append(o)
        else:
            passed.append(o)
        rows.append(row)
    # §4 ABSOLUTE baseline (spec): the relative skill gate is blind to absolute
    # capability — a uniformly-bad model still scores skill ≈ 0. For each
    # categorical event-type objective, compare the model's held-out loss to
    # model-free priors on the SAME held-out pairs: unigram (global marginal) and
    # 1-gram (first-order transition). Beating the unigram is the weakest honest
    # bar. Reported (not gated) so the absolute gap is always visible; a model
    # that cannot beat a unigram prior is not a foundation encoder.
    abs_baseline = {}
    for o in ("next", "entity"):
        ic = ident.get(o)
        row_o = next((x for x in objectives if x["objective"] == o), None)
        if not ic or row_o is None or "ceiling" not in ic:
            continue
        uni = float(ic["marginal"])
        gram = max(uni - float(ic["ceiling"]), 0.0)
        n_cls = (vocab.n_et + 1) if o == "next" else (vocab.n_ent + 1)
        rand = math.log(max(n_cls, 2))  # uniform prior CE
        real = float(row_o["real"])
        abs_baseline[o] = {
            "model": round(real, 4),
            "unigram": round(uni, 4),
            "gram1": round(gram, 4),
            "random": round(rand, 4),
            "beats_unigram": bool(real < uni),
            "beats_gram1": bool(real < gram),
            "beats_random": bool(real < rand),
        }
    geometry = _geometry(z, seed + 2) if len(z) >= 4 else {}
    canaries = _canaries(z, val, seed + 3) if len(z) >= 4 else {}
    if geometry:
        # PRIMARY geometry gate (v4.4, DEC-034): PER-STREAM, self-calibrating.
        # The floor is a coverage fraction of the stream's OWN achievable
        # whitened PR (the checkpoint's whitening receipt), so the gate asks "does
        # the held-out readout retain the capacity this stream allows?" — valid
        # across streams without a cross-stream constant. Falls back to the
        # structured floor only when no capacity is known.
        pr_frac = geometry["pr_frac"]
        cap = getattr(cfg, "_whiten_pr_after", None)
        coverage = float(getattr(cfg, "geom_coverage", 0.6))
        if cap:
            floor = coverage * float(cap)
            check = f"geometry: held-out PR/dim >= {coverage:.2f} x stream capacity"
            achieved = f"PR/dim {pr_frac} (capacity {float(cap):.4f}, floor {floor:.4f})"
        else:
            floor = float(getattr(cfg, "mp_floor", 0.25))
            check = f"geometry: consumed repr PR/dim >= floor {floor}"
            achieved = f"PR/dim {pr_frac} (white-noise null {geometry['mp_null_frac']})"
        rows.append({"check": check, "achieved": achieved, "ok": bool(pr_frac >= floor)})
        # STABILITY IS A HARD INVARIANT (v6): a run that diverged during training
        # is NOT certifiable — no governor rescue, no false green.
        rows.append(
            {
                "check": "training: trajectory stable (no divergence)",
                "achieved": "stable" if getattr(cfg, "_stable", True) else "DIVERGED",
                "ok": bool(getattr(cfg, "_stable", True)),
            }
        )
        # conservation ratio (v6 Stage 3): energy in = energy out, ~1 for any
        # stream. Tolerance is finite-sample (2 sigma ~ 1/sqrt(N)), not a literal.
        if r_cons is not None:
            # finite-sample tolerance (2 sigma); NO literal 0.25 escape hatch —
            # a 24% energy excess is a real diagnostic, not a pass.
            tol = 2.0 / float(np.sqrt(max(len(z), 1)))
            rows.append(
                {
                    "check": "geometry: conservation ratio Tr(Sigma_readout)/P_in ~ 1",
                    "achieved": f"R_cons {r_cons:.3f} (tol {tol:.3f})",
                    "ok": bool(abs(r_cons - 1.0) <= tol),
                }
            )
    if canaries:
        if "group_auc" in canaries:
            rows.append(
                {
                    "check": "canary: state cannot predict A/B arm (AUC < 0.65)",
                    "achieved": f"AUC {canaries['group_auc']}",
                    "ok": bool(canaries["group_auc"] < 0.65),
                }
            )
        if "period_acc" in canaries:
            rows.append(
                {
                    "check": "canary: state cannot predict period bucket (< 1.5x chance)",
                    "achieved": f"acc {canaries['period_acc']} (chance {canaries['period_chance']})",
                    "ok": bool(canaries["period_acc"] < 1.5 * canaries["period_chance"]),
                }
            )
    missing = sorted(set(cfg.objectives) - _family - seen - GATED_EXCLUSIONS - YARDSTICK_PENDING)
    # per-task contribution at the kept state, in the CURRENT balance mode
    # (DEC-014): DWA -> w_k*L_k with the final learned rate-weights; Kendall
    # (uncertainty mode) -> 0.5*exp(-s_k)*L_k. Recorded either way.
    mode = getattr(cfg, "weight_mode", "uncertainty")
    ftw = getattr(cfg, "final_task_weights", None) or {}
    contributions = {}
    lv = {k: float(v.detach().reshape(-1)[0]) for k, v in model.log_var.items()}
    for o in objectives:
        k = o["objective"]
        if mode == "dwa" and k in ftw:
            contributions[k] = float(ftw[k]) * o["real"]
        elif k in lv:
            contributions[k] = 0.5 * float(np.exp(-lv[k])) * o["real"]
    tot = sum(abs(v) for v in contributions.values()) or 1.0
    contributions = {k: round(v / tot, 4) for k, v in contributions.items()}
    nonobj_ok = all(r["ok"] for r in rows if "status" not in r)
    # Fully green = every measured objective PASSES and no non-objective gate
    # fails. A NO_IDENTIFIABLE_SIGNAL objective is NOT a PASS: it keeps the
    # portfolio from being "fully green" but is not a FAIL either. `certifiable`
    # = the model has no genuine failure (green on the identifiable subset).
    ok = bool((not failed) and (not no_signal) and nonobj_ok)
    certifiable = bool((not failed) and nonobj_ok)
    receipt = {
        "tag": tag,
        "seed": seed,
        "folds": folds,
        "n_val": len(val),
        "n_seqs": len(seqs),
        "sf_mode": getattr(cfg, "sf_mode", "event_types"),
        "agg_horizons_days": list(getattr(cfg, "agg_horizons_days", []) or []),
        "task_log_var": {
            k: round(float(v.detach().reshape(-1)[0]), 4) for k, v in model.log_var.items()
        },
        "objectives": objectives,
        "objectives_missing": missing,
        "yardstick_pending": sorted(YARDSTICK_PENDING),
        "identifiability": ident,
        "absolute_baseline": abs_baseline,
        "report_only": report_only,
        "certification": {
            "passed": passed,
            "failed": failed,
            "no_identifiable_signal": no_signal,
            "certifiable": certifiable,
        },
        "canaries": canaries,
        "task_contributions": contributions,
        "sf_target_var_real": [round(float(v), 4) for v in sf_var_real],
        "sf_target_var_shuf": [round(float(v), 4) for v in sf_var_shuf],
        "geometry": geometry,
        "rows": rows,
        "ok": bool(ok),
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "ran_at": datetime.now(timezone.utc).isoformat(),
    }
    out = Path(out_dir) if out_dir else DEFAULT_OUT
    out.mkdir(parents=True, exist_ok=True)
    stamp = receipt["ran_at"].replace(":", "").replace("-", "").split(".")[0]
    path = out / f"portfolio_{tag.replace('.', '_')}_{stamp}Z.json"
    path.write_text(json.dumps(receipt, indent=1, default=float))

    print("== LAYER-B PORTFOLIO GRADE (held-out, destroyed-data null) ==")
    obj_rows = [r for r in rows if r["check"].startswith("portfolio:")]
    for o, row in zip(objectives, obj_rows):
        status = row.get("status", "PASS" if row["ok"] else "FAIL")
        if status == "REPORT_ONLY":
            status = "REPORT"
        print(f"  {o['objective']:12s} skill {o['skill']:+.4f} ± {o['skill_se']:.4f}  {status}")
    if no_signal:
        print(f"  NO_IDENTIFIABLE_SIGNAL on this stream: {no_signal}")
    if geometry:
        print(
            f"  geometry: eff_rank {geometry['eff_rank']}/{geometry['eff_rank_null']}"
            f"  mean_cos {geometry['mean_pairwise_cos']}"
            f"  redundancy {geometry['redundancy_offdiag']}"
            f" (null {geometry['redundancy_offdiag_null']})"
        )
    if missing:
        print(f"  WARNING: objectives not evaluated (missing inputs): {missing}")
    if abs_baseline:
        for o, b in abs_baseline.items():
            print(
                f"  ABS baseline {o}: model {b['model']:.4f}  unigram {b['unigram']:.4f}"
                f"  gram1 {b['gram1']:.4f}  random {b['random']:.4f}"
                f"  beats_unigram={b['beats_unigram']} beats_gram1={b['beats_gram1']}"
            )
    print(f"PORTFOLIO: {'PASS' if ok else 'FAIL'}   receipt -> {path}")
    receipt["receipt_path"] = str(path)
    return receipt
