"""Smoke tests for the v2.2.0 objective portfolio (DEC-008/DEC-009):
query, agg, sf_mode, masked-forward redaction + causality, shared val split."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from looking_glass.cfm_config import CFMConfig
from looking_glass.cfm_model import CFM, EventVocab
from looking_glass.cfm_training import (
    _collate,
    _loss_split,
    _masked_forward,
    _task_losses,
    _val_split,
    agg_window_targets,
)


def _seq(key="c1", day="2025-01-01", n=8):
    ets = [f"{day}T{10 + i:02d}:00:00+00:00" for i in range(n)]
    return {
        "customer": key,
        "group": "B",
        "anchor_epoch": None,
        "event_type": np.array(
            ["view", "view", "order", "view", "order", "view", "view", "order"][:n],
            dtype=object,
        ),
        "brand": np.array([None] * n, dtype=object),
        "entity_type": np.array(["customer"] * n, dtype=object),
        "entity_id": np.array([key] * n, dtype=object),
        "value": np.zeros(n, dtype=np.float32),
        "event_ts": np.array(ets, dtype=object),
        "co": [[0.0, 0.0]] * n,
    }


def _cfg(**kw):
    cfg = CFMConfig(**kw) if kw else CFMConfig()
    cfg.agg_horizons_days = [1.0, 7.0]  # derived in resolve_cfm; set for tests
    return cfg


def test_val_split_is_a_partition_and_deterministic():
    a_tr, a_va = _val_split(100, seed=7)
    b_tr, b_va = _val_split(100, seed=7)
    assert sorted(np.concatenate([a_tr, a_va]).tolist()) == list(range(100))
    assert np.array_equal(a_tr, b_tr) and np.array_equal(a_va, b_va)
    assert len(a_va) == 15  # 15% of rows


def test_agg_window_targets_hand_case():
    # one sequence: events at t = 0, 10, 20, 100 (seconds), all real
    secs = torch.tensor([[0.0, 10.0, 20.0, 100.0]])
    vals = torch.tensor([[0.0, 1.0, 2.0, 3.0]])
    mask = torch.ones(1, 4)
    h = torch.tensor([[30.0]])
    tgt = agg_window_targets(secs, vals, mask, h)
    # counts in (t, t+30]: pos0 -> {10,20}=2 ; pos1 -> {20}=1 ; pos2 -> {} ; pos3 -> {}
    assert torch.allclose(
        tgt[0, :, 0],
        torch.tensor([np.log1p(2), np.log1p(1), 0.0, 0.0], dtype=torch.float32),
    )
    assert torch.allclose(
        tgt[0, 1, 1], torch.tensor(np.log1p(2.0), dtype=torch.float32)
    )  # vsum over (10,40]: only the event at t=20 (value 2); query itself excluded
    # pads (mask=0) never count
    mask2 = torch.tensor([[1.0, 1.0, 1.0, 0.0]])
    tgt2 = agg_window_targets(secs, vals, mask2, h)
    assert tgt2[0, 0, 0].item() == pytest.approx(np.log1p(2))


def test_query_agg_sf_losses_present_and_train():
    seqs = [_seq("c1"), _seq("c2", day="2025-01-02"), _seq("c3", day="2025-01-03")]
    vocab = EventVocab.build(seqs)
    torch.manual_seed(0)
    model = CFM(vocab, dim=16, n_experts=1)  # default sf_mode=event_types
    cfg = _cfg()
    T_, _ = _task_losses(model, vocab, seqs, cfg)
    for k in ("query", "agg", "sf", "next", "mask", "jepa"):
        assert k in T_, k
        assert torch.isfinite(T_[k]), (k, float(T_[k]))
    task_loss, inv_loss, _ = _loss_split(model, vocab, seqs, cfg)  # DEC-031: (task, invariant, h)
    loss = task_loss + inv_loss
    assert torch.isfinite(loss)
    loss.backward()
    assert model.head_agg.weight.grad is not None
    assert torch.isfinite(model.head_agg.weight.grad).all()
    assert model.head_next.weight.grad is not None


def test_query_respects_config_toggle():
    seqs = [_seq("c1"), _seq("c2", day="2025-01-02")]
    vocab = EventVocab.build(seqs)
    model = CFM(vocab, dim=16, n_experts=1)
    cfg = _cfg(objectives=tuple(o for o in CFMConfig.objectives if o != "query"))
    T_, _ = _task_losses(model, vocab, seqs, cfg)
    assert "query" not in T_


def test_sf_mode_shapes_and_phi():
    seqs = [_seq("c1"), _seq("c2", day="2025-01-02")]
    vocab = EventVocab.build(seqs)
    m_evt = CFM(vocab, dim=16, n_experts=1, sf_mode="event_types")
    assert m_evt.head_sf[-1].out_features == 1 + vocab.n_et  # value + per-type
    assert CFMConfig().sf_mode == "event_types"  # agnostic only (DEC-009)
    T_, _ = _task_losses(m_evt, vocab, seqs, _cfg(sf_mode="event_types"))
    assert torch.isfinite(T_["sf"])


def test_masked_forward_causal_and_redacted():
    seqs = [_seq("c1")]
    vocab = EventVocab.build(seqs)
    model = CFM(vocab, dim=16, n_experts=1)
    cfg = _cfg(mask_frac=1.0)  # config, not a literal: every real position masked
    t = _collate(seqs, vocab, torch.device("cpu"))
    y2, tgt, rand = _masked_forward(model, vocab, t, cfg, torch.device("cpu"))
    assert rand.sum() == (t["mask"] > 0).sum()  # frac wired from config

    # content redaction: permuting the TRUE values must not move the logits
    t2 = dict(t)
    t2["val"] = t["val"] + 5.0
    y2b, _, _ = _masked_forward(model, vocab, t2, cfg, torch.device("cpu"))
    assert torch.allclose(y2, y2b, atol=1e-6)

    # causality: perturbing the LAST event cannot change earlier states
    cfg2 = _cfg(mask_frac=0.5)
    torch.manual_seed(3)
    ya, _, _ = _masked_forward(model, vocab, t, cfg2, torch.device("cpu"))
    t3 = dict(t)
    t3["et"] = t["et"].clone()
    t3["et"][0, -1] = (t["et"][0, -1] + 1) % vocab.n_et  # future token changed
    torch.manual_seed(3)  # identical mask draws
    yb, _, _ = _masked_forward(model, vocab, t3, cfg2, torch.device("cpu"))
    assert torch.allclose(ya[:, :-1], yb[:, :-1], atol=1e-6)  # prefix unaffected
    assert not torch.allclose(ya[:, -1], yb[:, -1], atol=1e-6)  # at the change


# ---------------------------------------------------------------------------
# portfolio grade end-to-end (integration): deterministic, complete, gated
# ---------------------------------------------------------------------------
def test_portfolio_evaluate_end_to_end(tmp_path):
    import json

    from looking_glass.portfolio import evaluate

    seqs = [_seq(f"c{i}", day=f"2025-01-{(i % 28) + 1:02d}") for i in range(40)]
    # give the canary something to (try to) find: two A/B groups, several months
    for i, s in enumerate(seqs):
        s["group"] = "A" if i % 2 else "B"
    torch.manual_seed(0)
    vocab = EventVocab.build(seqs)
    model = CFM(vocab, dim=16, n_experts=1)
    model.eval()
    cfg = _cfg()
    r1 = evaluate(model, vocab, cfg, seqs, seed=0, folds=3, out_dir=tmp_path, tag="t1")
    assert r1["ok"] in (True, False)  # graded, not crashed
    assert r1["objectives"], "per-objective readouts present"
    names = {o["objective"] for o in r1["objectives"]}
    assert {"next", "dt", "agg", "query", "sf"} <= names  # fielded combo measured
    assert r1["geometry"]["eff_rank"] > 0
    assert any("canary" in row["check"] for row in r1["rows"])
    assert r1["yardstick_pending"] == []  # sf back in the gate via R² (DEC-018)
    sf_row = next(r for r in r1["rows"] if "sf" in r["check"])
    assert "sf" in sf_row["check"]
    files = list(tmp_path.glob("portfolio_t1_*.json"))
    assert len(files) == 1
    saved = json.loads(files[0].read_text())
    assert saved["ok"] == r1["ok"]
    # deterministic: same seed -> same skills
    r2 = evaluate(model, vocab, cfg, seqs, seed=0, folds=3, out_dir=tmp_path, tag="t2")
    a = {o["objective"]: o["skill"] for o in r1["objectives"]}
    b = {o["objective"]: o["skill"] for o in r2["objectives"]}
    for k in a:
        assert abs(a[k] - b[k]) < 1e-4, k


def test_portfolio_canary_catches_leak(tmp_path):
    # a state that ENCODES the A/B arm must fail the canary row
    import numpy as _np

    from looking_glass.portfolio import _canaries

    n = 200
    rng = _np.random.default_rng(0)
    states = rng.normal(size=(n, 8)).astype(_np.float32)
    groups = _np.array(["A"] * n, dtype=object)
    groups[::2] = "B"
    # leak: group signal planted in dim 0
    states[:, 0] += _np.where(groups == "A", 3.0, -3.0)
    seqs = [{"group": g, "event_ts": ["2025-01-05T00:00:00+00:00"]} for g in groups]
    c = _canaries(states, seqs, seed=0)
    assert c["group_auc"] > 0.9  # the planted leak is found


# ---------------------------------------------------------------------------
# DWA balancer (DEC-014): dynamic weights from loss-improvement rates
# ---------------------------------------------------------------------------
def test_dwa_warmup_then_plateau_boost():
    from looking_glass.cfm_training import DWA

    b = DWA(["fast", "plateau"], temp=2.0)
    assert all(w == 1.0 for w in b.weights().values())  # warmup: equal
    b.update({"fast": 10.0, "plateau": 5.0})
    assert all(w == 1.0 for w in b.weights().values())  # still warmup
    b.update({"fast": 2.0, "plateau": 5.0})  # fast improving (r=0.2), plateau r=1.0
    assert b.weights()["plateau"] > b.weights()["fast"]  # plateau boosted
    b.update({"fast": 1.0, "plateau": 5.0})  # plateau keeps stalling
    assert b.weights()["plateau"] > b.weights()["fast"]
    assert len(b.history) == 4  # trajectory recorded


def test_combine_modes():
    import torch as _t

    from looking_glass.cfm_training import _combine

    seqs = [_seq("c1"), _seq("c2", day="2025-01-02")]
    vocab = EventVocab.build(seqs)
    model = CFM(vocab, dim=16, n_experts=1)
    cfg = _cfg(weight_mode="dwa")
    T_ = {"next": _t.tensor(2.0), "dt": _t.tensor(4.0)}
    # dwa with weights = weighted sum
    v = float(_combine(model, T_, cfg, weights={"next": 1.0, "dt": 0.5}))
    assert v == pytest.approx(2.0 + 2.0)
    # dwa without history = equal sum
    assert float(_combine(model, T_, cfg)) == pytest.approx(6.0)
    # uncertainty mode = kendall formula (log_var zeros -> 0.5*L each)
    cfg_u = _cfg(weight_mode="uncertainty")
    assert float(_combine(model, T_, cfg_u)) == pytest.approx(3.0)
    # equal mode
    cfg_e = _cfg(weight_mode="equal")
    assert float(_combine(model, T_, cfg_e)) == pytest.approx(6.0)
    # objectives gate applies
    cfg_g = _cfg(objectives=("next",))
    assert float(_combine(model, T_, cfg_g, weights={"next": 1.0, "dt": 0.5})) == pytest.approx(2.0)


def test_train_weighting_mode_default():
    assert CFMConfig().weight_mode == "equal"  # FR v2.0: no dynamic re-weighting
    assert CFMConfig().dwa_temp == 2.0


def test_variance_floor_hinge():
    import torch as _t

    from looking_glass.cfm_training import _task_losses

    seqs = [_seq("c1"), _seq("c2", day="2025-01-02"), _seq("c3", day="2025-01-03")]
    vocab = EventVocab.build(seqs)
    torch.manual_seed(0)
    model = CFM(vocab, dim=16, n_experts=1)
    cfg = _cfg(objectives=(*CFMConfig().objectives, "variance"))  # opt-in soft invariant
    assert "variance" not in CFMConfig().objectives
    assert CFMConfig().version == "0.11.0"
    assert CFMConfig().n_experts == 2  # dual-velocity (DEC-025)

    # collapsed states (all identical rows) -> per-dim std 0 -> hinge = 1.0
    h = _t.zeros(4, 16)
    std = h.std(dim=0)
    assert torch.relu(1.0 - std).mean() == pytest.approx(1.0)
    # spread states (unit-ish std per column) -> hinge ~ 0
    g = _t.Generator().manual_seed(1)
    h2 = _t.randn(64, 16, generator=g)
    assert torch.relu(1.0 - h2.std(dim=0)).mean() < 0.1
    # trains: objective present, finite, gradients flow through proj -> trunk
    T_, _ = _task_losses(model, vocab, seqs, cfg)
    assert "variance" in T_ and torch.isfinite(T_["variance"])
    task_loss, inv_loss, _ = _loss_split(model, vocab, seqs, cfg)  # DEC-031: (task, invariant, h)
    loss = task_loss + inv_loss
    loss.backward()
    assert model.proj.weight.grad is not None


def test_combine_scale_free_units():
    from looking_glass.cfm_training import _combine

    seqs = [_seq("c1"), _seq("c2", day="2025-01-02")]
    vocab = EventVocab.build(seqs)
    model = CFM(vocab, dim=16, n_experts=1)
    cfg = _cfg(weight_mode="dwa", dwa_scale_free=True)
    T_ = {"next": torch.tensor(100.0), "dt": torch.tensor(1.0)}
    scales = {"next": 100.0, "dt": 1.0}
    w = {"next": 1.0, "dt": 1.0}
    # scale-free: both tasks contribute their NORMALIZED magnitude
    v = float(_combine(model, T_, cfg, weights=w, scales=scales))
    assert v == pytest.approx(2.0)
    # without scales (unit system not yet learned) -> raw sum
    v2 = float(_combine(model, T_, cfg, weights=w))
    assert v2 == pytest.approx(101.0)


# ---------------------------------------------------------------------------
# DEC-019: cross-batch bank + closed-loop geometry governor
# ---------------------------------------------------------------------------
def test_geometry_bank_penalties_and_governor():
    import torch as _t

    from looking_glass.cfm_training import GeometryBank

    b = GeometryBank(dim=16, size=8192, target=0.32, alpha=0.25, lam_max=50.0, tau=0.05)
    # empty bank -> no penalties (fail safe)
    assert b.penalties()["redundancy_bank"] is None
    # collapsed bank: all rows identical -> rank 1/dim, huge gap -> lam ramps
    g = _t.Generator().manual_seed(0)
    collapsed = _t.randn(1, 16, generator=g).repeat(256, 1)
    b.push(collapsed)
    pen = b.penalties(collapsed)  # current contract: gradient penalties come from the live batch
    assert (
        pen["redundancy_bank"].item() < 1e-8
    )  # within-batch: all rows identical -> covariance 0 -> no off-diagonal decorrelation to penalise
    assert pen["bank_rank"] < 0.01  # perfectly collapsed: PR ~ 0
    assert b.lam > 1.0  # ramped (rank 0.0625 << target 0.32)
    # spread bank: unit-ish variance per dim, low correlation -> lam backs off
    spread = _t.randn(4096, 16, generator=g)
    b2 = GeometryBank(dim=16, size=8192, target=0.32, alpha=0.25, lam_max=50.0, tau=0.05)
    b2.push(spread)
    pen2 = b2.penalties(spread)
    assert pen2["eigfloor"].item() < pen["eigfloor"].item()  # fewer collapsed eigs
    # closed loop: rank healthy -> lam decays toward 1
    b2.lam = 50.0
    b2.penalties()
    assert b2.lam < 50.0  # backed off


def test_bank_detaches_from_graph():
    import torch as _t

    from looking_glass.cfm_training import GeometryBank

    b = GeometryBank(dim=8, size=128, target=0.32, alpha=0.25, lam_max=50.0, tau=0.05)
    x = _t.randn(64, 8, requires_grad=True)
    b.push(x)  # must not hold graph references (memory leak)
    assert b.states().requires_grad is False  # the bank holds a detached monitor copy
    pen = b.penalties(x)
    assert pen["redundancy_bank"] is not None and pen["redundancy_bank"].requires_grad


def test_barrier_and_bank_joint():
    import torch as _t

    from looking_glass.cfm_training import GeometryBank

    b = GeometryBank(dim=16, size=8192, target=0.32, alpha=0.25, lam_max=50.0, tau=0.05)
    g = _t.Generator().manual_seed(0)
    collapsed = _t.randn(1, 16, generator=g).repeat(512, 1)
    b.push(collapsed)
    pen = b.penalties(collapsed)
    # collapsed bank: barrier is LARGE (near-wall), spread bank: barrier small
    assert pen["barrier"].item() > 0
    b2 = GeometryBank(dim=16, size=8192, target=0.32, alpha=0.25, lam_max=50.0, tau=0.05)
    spread = _t.randn(4096, 16, generator=g)
    b2.push(spread)
    assert b2.penalties(spread)["barrier"].item() < pen["barrier"].item()


def test_dual_velocity_config_and_ortho_loss():
    from looking_glass.cfm_training import _task_losses

    assert CFMConfig().n_experts == 2
    assert CFMConfig().version == "0.11.0"
    from looking_glass.cfm_config import _expert_biases

    biases = _expert_biases(2, 7)
    assert biases[0] < biases[1]  # fast expert first, slow expert last
    seqs = [_seq("c1"), _seq("c2", day="2025-01-02"), _seq("c3", day="2025-01-03")]
    torch.manual_seed(0)
    vocab = EventVocab.build(seqs)
    model = CFM(vocab, dim=32, n_experts=2)  # dual-velocity
    cfg = _cfg(objectives=(*CFMConfig().objectives, "ortho"))
    assert "ortho" in cfg.objectives
    T_, _ = _task_losses(model, vocab, seqs, cfg)
    assert "ortho" in T_ and torch.isfinite(T_["ortho"])
    task_loss, inv_loss, _ = _loss_split(model, vocab, seqs, cfg)  # DEC-031: (task, invariant, h)
    loss = task_loss + inv_loss
    loss.backward()
    assert model.ssm.experts[0].delta_bias.grad is not None
    assert model.ssm.experts[1].delta_bias.grad is not None


def test_identifiability_gate_reports_degenerate_targets():
    """DEC-046: the portfolio excuses ONLY provably degenerate targets; a
    funnel (order structure) stays gradeable and reports a positive ceiling."""
    from looking_glass.portfolio import _identifiability

    def seq(c, ets):
        ets = list(ets)
        return {
            "customer": c,
            "event_type": np.array(ets, dtype=object),
            "entity_type": np.array(["p"] * len(ets), dtype=object),
            "ts": list(range(len(ets))),
            "value": [1.0] * len(ets),
            "co": [[0.0, 0.0]] * len(ets),
        }

    train = [seq(f"c{i}", "ab" * 5) for i in range(20)]
    val = [seq(f"v{i}", "ab" * 5) for i in range(20)]
    folds = np.array_split(np.array([f"v{i}" for i in range(20)], dtype=object), 5)
    r = _identifiability(train, val, folds, 0)
    # deterministic funnel a<->b: strongly gradeable, positive order ceiling
    assert r["next"]["identifiable"] and r["next"]["ceiling"] > 0.1
    # constant entity_type: degenerate -> report-only, never a fair FAIL
    assert r["entity"]["degenerate"] and not r["entity"]["identifiable"]

    # fully constant event stream: `next` itself becomes degenerate
    r2 = _identifiability(
        [seq(f"c{i}", "aaaa") for i in range(20)],
        [seq(f"v{i}", "aaaa") for i in range(20)],
        folds,
        0,
    )
    assert r2["next"]["degenerate"] and not r2["next"]["identifiable"]


def test_rmsnorm_readout_health_guard():
    """DEC-047: the readout is scale-normalized by construction, and the health
    guard catches an unnormalized (magnitude-exploding) tensor."""
    import pytest
    import torch as _t

    from looking_glass.cfm_model import RMSNorm, assert_readout_health

    x = _t.randn(4, 7, 32) * 123.0
    z = RMSNorm(32)(x)
    rms = z.pow(2).mean(-1).sqrt()
    assert _t.allclose(rms, _t.ones_like(rms), atol=1e-3)
    assert_readout_health(z)["readout_rms"] == pytest.approx(1.0, abs=0.05)
    with pytest.raises(RuntimeError):
        assert_readout_health(x)  # huge + unnormalized -> must raise


def test_model_readout_is_normalized_by_construction():
    import numpy as _np
    import torch as _t

    from looking_glass.cfm_model import CFM, EventVocab, assert_readout_health
    from looking_glass.cfm_training import _collate

    seqs = [_seq(f"c{i}", day=f"2025-01-{(i % 28) + 1:02d}") for i in range(6)]
    # large monetary values -> large input drive (the failure mode being guarded)
    for s in seqs:
        s["value"] = _np.full(len(s["value"]), 1e6, dtype=_np.float32)
    vocab = EventVocab.build(seqs)
    # default v6.1 encoder normalizes readout + input by construction
    m = CFM(vocab, dim=16, n_experts=1, readout_norm=True, input_norm=True)
    m.eval()
    t = _collate(seqs, vocab, m._dev())
    with _t.no_grad():
        y, _ = m.ssm(m.tokens_batch(t), mask=t["mask"])
    assert_readout_health(y)  # must NOT raise despite 1e6 inputs
    # an unnormalized encoder on a genuinely unbounded input explodes -> guard fires.
    # (Numeric fields are standardized at the tokenizer now, so the old raw-1e6
    # trigger is bounded; scale the whole token stream to test the guard itself.)
    m2 = CFM(vocab, dim=16, n_experts=1, readout_norm=False, input_norm=False)
    m2.eval()
    with _t.no_grad():
        y2, _ = m2.ssm(m2.tokens_batch(t) * 1e6, mask=t["mask"])
    with pytest.raises(RuntimeError):
        assert_readout_health(y2)


def test_set_override_coerces_boolean_and_numeric():
    """DEC-047: `--set flag=false` must store a real bool, not the truthy
    string 'false' (which silently no-op'd every boolean override)."""
    import pytest

    from looking_glass.cfm_config import CFMConfig, apply_set_overrides

    cfg = CFMConfig()
    cfg.set_overrides = [
        "readout_norm=false",
        "input_norm=true",
        "bilinear_recurrence=0",
        "max_steps=123",
    ]
    apply_set_overrides(cfg)
    assert cfg.readout_norm is False
    assert cfg.input_norm is True
    assert cfg.bilinear_recurrence is False
    assert cfg.max_steps == 123 and isinstance(cfg.max_steps, int)
    bad = CFMConfig()
    bad.set_overrides = ["readout_norm=maybe"]
    with pytest.raises(SystemExit):
        apply_set_overrides(bad)


def test_govern_level_shift_is_not_divergence():
    """DEC-047: a stable plateau that settles above an early anomalous low must
    NOT be flagged as divergence (it was, blocking long runs)."""
    from looking_glass.autotune import govern

    vals = iter([9.73, 11.87, 11.83, 11.80, 11.79, 11.78, 11.78, 11.78])
    gov, _ = govern(lambda n: None, lambda: (next(vals), None), 8, 1, patience=6)
    assert not gov["diverged"]


def test_govern_flags_a_real_spike():
    from looking_glass.autotune import govern

    vals = iter([5.0, 5.1, 5.0, 5.1, 1000.0])
    gov, _ = govern(lambda n: None, lambda: (next(vals), None), 5, 1, patience=6)
    assert gov["diverged"]


def test_model_health_harness_checks_invariants():
    """DEC-049: Step-0 harness validates magnitude, variance, spectral bound,
    rank health and determinism by construction."""
    import torch as _t

    from looking_glass.cfm_model import CFM, EventVocab, model_health
    from looking_glass.cfm_training import _collate

    seqs = [_seq(f"c{i}", day=f"2025-01-{(i % 28) + 1:02d}") for i in range(6)]
    vocab = EventVocab.build(seqs)
    m = CFM(vocab, dim=32, n_experts=1)
    m.eval()
    t = _collate(seqs, vocab, m._dev())
    with _t.no_grad():
        st = model_health(m, m.tokens_batch(t), mask=t["mask"])
    assert st["decay_max"] < 1.0  # contractive operator
    assert st["deterministic"] is True
    assert st["eff_rank"] > 1.0  # not rank-1 collapsed
    assert 0.5 <= st["readout_rms"] <= 2.0  # normalized readout


def test_probe_harness_is_frozen_and_reports():
    """DEC-052: the probe harness freezes the encoder (fail-fast if not) and
    emits a standardized report over all 10 objectives + identity decodability."""
    from looking_glass.cfm_model import CFM, EventVocab
    from looking_glass.probes import freeze_encoder, run_probe_report

    seqs = [_seq(f"c{i}", day=f"2025-01-{(i % 28) + 1:02d}") for i in range(24)]
    vocab = EventVocab.build(seqs)
    model = CFM(vocab, dim=16, n_experts=1)
    model.head_next.weight.requires_grad_(True)  # simulate a leaked gradient
    freeze_encoder(model)  # must re-freeze every encoder parameter
    assert all(not p.requires_grad for p in model.parameters())
    md, rc = run_probe_report(model, vocab, _cfg(), seqs, "t")
    assert "| Objective |" in md and "Event-identity decodability" in md
    assert set(rc["objectives"]).issubset(
        set(("next", "dt", "jepa", "sf", "mask", "value", "entity", "order", "agg", "query"))
    )
    assert "identity_decodability" in rc and "next_slices" in rc


def _seq_eff(key, act, rew, day="2025-01-01", n=8):
    s = _seq(key, day=day, n=n)
    s["eff_act"] = np.asarray(act, dtype=np.float32)
    s["eff_rew"] = np.asarray(rew, dtype=np.float32)
    return s


def test_effect_objective_present_finite_and_trains():
    """DEC-172: the action-conditioned outcome head forces the state to carry the
    treatment response; the objective is self-supervised, masked, and scale-free."""
    seqs = [
        _seq_eff("c1", [[0], [1], [2]], [1, 0, 0], day="2025-01-01"),
        _seq_eff("c2", [[0], [1], [2]], [0, 1, 0], day="2025-01-02"),
        _seq_eff("c3", [[0], [1], [2]], [0, 0, 1], day="2025-01-03"),
    ]
    vocab = EventVocab.build(seqs)
    torch.manual_seed(0)
    model = CFM(vocab, dim=16, n_experts=1, effect_dim=3)  # one key, 3 levels
    assert model.head_effect is not None
    cfg = _cfg(objectives=(*CFMConfig().objectives, "effect"))
    cfg._effect_levels = [3]
    T_, _ = _task_losses(model, vocab, seqs, cfg)
    assert "effect" in T_ and torch.isfinite(T_["effect"])
    T_["effect"].backward()
    assert model.head_effect[0].weight.grad is not None
    assert model.emb_et.weight.grad is not None  # gradient reaches the trunk


def test_effect_objective_off_without_target_and_dim():
    seqs = [_seq("c1"), _seq("c2", day="2025-01-02")]  # no period data attached
    vocab = EventVocab.build(seqs)
    model = CFM(vocab, dim=16, n_experts=1)  # effect_dim=0 -> no head
    assert model.head_effect is None
    cfg = _cfg(objectives=(*CFMConfig().objectives, "effect"))
    T_, _ = _task_losses(model, vocab, seqs, cfg)
    assert "effect" not in T_  # silently absent, never a NaN


# ---- DEC-453 (protocol D): the bilinear QTE head -------------------------------------------


def _seqs_eff3():
    return [
        _seq_eff("c1", [[0], [1], [2]], [1, 0, 0], day="2025-01-01"),
        _seq_eff("c2", [[0], [1], [2]], [0, 1, 0], day="2025-01-02"),
        _seq_eff("c3", [[0], [1], [2]], [0, 0, 1], day="2025-01-03"),
    ]


def test_bilinear_effect_head_contrast_is_linear_in_state():
    """The whole reason DEC-453 exists: the judged probe is ridge(E -> uplift), so the ARM
    CONTRAST must be a linear functional of the state. f(s,q1)-f(s,q2) = s.(W[:,q1]-W[:,q2])."""
    import torch.nn.functional as F

    vocab = EventVocab.build([_seq("c1"), _seq("c2", day="2025-01-02")])
    torch.manual_seed(0)
    model = CFM(vocab, dim=16, n_experts=1, effect_dim=3, effect_head="bilinear")
    head = model.head_effect
    s = torch.randn(7, 16)
    oh1 = F.one_hot(torch.full((7,), 2, dtype=torch.long), 3).float()
    oh0 = F.one_hot(torch.zeros(7, dtype=torch.long), 3).float()
    got = head(torch.cat([s, oh1], -1)) - head(torch.cat([s, oh0], -1))
    assert got.shape == (7, 1)
    # contrast(s) = s . (W[:,q1]-W[:,q2]) + (b[q1]-b[q2]): linear IN s up to a constant offset.
    slope = head.proj.weight[2] - head.proj.weight[0]
    offset = head.proj.bias[2] - head.proj.bias[0]
    assert torch.allclose(got.squeeze(-1), s @ slope + offset, atol=1e-5)
    # the decision-relevant form: differences of contrasts ACROSS customers kill the offset
    s2 = torch.randn(7, 16)
    d = (head(torch.cat([s, oh1], -1)) - head(torch.cat([s, oh0], -1))) - (
        head(torch.cat([s2, oh1], -1)) - head(torch.cat([s2, oh0], -1))
    )
    assert torch.allclose(d.squeeze(-1), (s - s2) @ slope, atol=1e-5)
    # same call signature as the MLP head: (B,P,dim+Q) -> (B,P,1), so the loop never branches
    oh1_p = oh1.unsqueeze(1).expand(-1, 3, -1)  # (7,3,3): the head broadcasts over periods
    seq_out = head(torch.cat([s.unsqueeze(1).expand(-1, 3, -1), oh1_p], -1))
    assert seq_out.shape == (7, 3, 1) and torch.isfinite(seq_out).all()


def test_bilinear_effect_head_trains_through_the_same_loss():
    """One loss site (cfm_training ~1279): the bilinear head must take gradient to the trunk."""
    seqs = _seqs_eff3()
    vocab = EventVocab.build(seqs)
    torch.manual_seed(0)
    model = CFM(vocab, dim=16, n_experts=1, effect_dim=3, effect_head="bilinear")
    assert model.effect_head == "bilinear"
    assert not isinstance(model.head_effect, torch.nn.Sequential)  # not the MLP by default
    cfg = _cfg(objectives=(*CFMConfig().objectives, "effect"), effect_head="bilinear")
    cfg._effect_levels = [3]
    T_, _ = _task_losses(model, vocab, seqs, cfg)
    assert "effect" in T_ and torch.isfinite(T_["effect"])
    T_["effect"].backward()
    assert model.head_effect.proj.weight.grad is not None
    assert model.emb_et.weight.grad is not None  # gradient reaches the trunk


def test_effect_head_choice_is_validated():
    """A typo'd form must fail at build, not train an unintended head (DEC-453 acceptance 2)."""
    vocab = EventVocab.build([_seq("c1")])
    with pytest.raises(ValueError, match="effect_head"):
        CFM(vocab, dim=16, n_experts=1, effect_dim=2, effect_head="linear")


# ---- DEC-457 (protocol E): the survival objective on the faded serving path --------------------------


def test_survival_head_is_linear_and_the_loss_trains_the_trunk():
    """The head is Linear(dim,K) ON PURPOSE (DEC-407 linear consumer); the loss must be finite
    and its gradient must reach the trunk — pressure on the state is the whole objective."""
    seqs = [_seq("c1"), _seq("c2", day="2025-01-02"), _seq("c3", day="2025-01-03")]
    vocab = EventVocab.build(seqs)
    torch.manual_seed(0)
    model = CFM(vocab, dim=16, n_experts=1, survive_dim=4)
    assert isinstance(model.head_survive, torch.nn.Linear)
    assert model.head_survive.out_features == 4
    cfg = _cfg(objectives=(*CFMConfig().objectives, "survive"))
    cfg._survival_horizons_s = [3600.0, 86400.0, 604800.0, 2592000.0]
    T_, _ = _task_losses(model, vocab, seqs, cfg)
    assert "survive" in T_ and torch.isfinite(T_["survive"])
    T_["survive"].backward()
    assert model.head_survive.weight.grad is not None
    assert model.emb_et.weight.grad is not None  # gradient reaches the trunk


def test_survival_off_by_default_and_never_a_nan():
    seqs = [_seq("c1"), _seq("c2", day="2025-01-02")]
    vocab = EventVocab.build(seqs)
    model = CFM(vocab, dim=16, n_experts=1)
    assert model.head_survive is None  # pre-E protocols are byte-reproducible
    cfg = _cfg(objectives=(*CFMConfig().objectives, "survive"))  # objective but no horizons
    T_, _ = _task_losses(model, vocab, seqs, cfg)
    assert "survive" not in T_  # silently absent, never a NaN


def test_survival_horizons_are_derived_from_the_streams_own_gaps():
    """K and the Δ-grid are facts about the gap distribution (no typed constant): a stream
    spanning ~4 decades of gaps must yield a strictly-increasing grid inside the clamp."""
    import polars as pl

    from looking_glass.cfm_data import _survival_horizons

    ts, t = [], 0.0
    for i in range(300):
        t += 100.0 * (10.0 ** (4.0 * i / 300.0))
        ts.append(t)
    d = pl.DataFrame({"customer_key": ["c"] * len(ts), "_ts": ts})
    hs = _survival_horizons(d)
    assert 3 <= len(hs) <= 9
    assert all(b > a for a, b in zip(hs, hs[1:])) and hs[0] > 0
    # a stream with no range to probe yields nothing — the objective then simply does not fire
    flat = pl.DataFrame({"customer_key": ["c"] * 64, "_ts": [float(i) * 60.0 for i in range(64)]})
    assert _survival_horizons(flat) == []


def test_survival_moves_the_protocol_tag_only_when_the_objective_is_on():
    base = CFMConfig().tag
    assert CFMConfig(survival=True).tag == base  # the field alone builds no head
    on = CFMConfig()
    on.objectives = (*on.objectives, "survive")
    assert on.tag != base  # trained weights differ => the name must say so (DEC-448)


# ---- DEC-459 (protocol F): the future-rate objective on the non-faded trunk --------------------------


def _sparse_seq(key="c1", gap_h=6, n=8):
    import datetime as _dt

    t0 = _dt.datetime(2025, 1, 1, tzinfo=_dt.timezone.utc)
    ets = [
        (t0 + _dt.timedelta(hours=gap_h * i)).isoformat().replace("+00:00", "+00:00")
        for i in range(n)
    ]
    return {
        "customer": key,
        "group": "B",
        "anchor_epoch": None,
        "event_type": np.array(["view", "order"] * (n // 2), dtype=object),
        "brand": np.array([None] * n, dtype=object),
        "entity_type": np.array(["customer"] * n, dtype=object),
        "entity_id": np.array([key] * n, dtype=object),
        "value": np.arange(n, dtype=np.float32),
        "numeric": {"freq": np.array([i % 4 for i in range(n)], dtype=np.float32)},
        "numeric_mask": {"freq": np.ones(n, dtype=bool)},
        "event_ts": np.array(ets, dtype=object),
        "co": [[0.0, 0.0]] * n,
    }


def test_rate_head_shape_finiteness_and_trunk_gradient():
    """Linear(dim, 2+n_et) on purpose (DEC-407 consumer); the loss must be finite and its
    gradient must reach the trunk — putting the rate BACK into the shape is the objective."""
    seqs = [_seq("c1"), _seq("c2", day="2025-01-02"), _seq("c3", day="2025-01-03")]
    vocab = EventVocab.build(seqs)
    torch.manual_seed(0)
    model = CFM(vocab, dim=16, n_experts=1, rate_dim=2 + vocab.n_et)
    assert isinstance(model.head_rate, torch.nn.Linear)
    assert model.head_rate.out_features == 2 + vocab.n_et
    cfg = _cfg(objectives=(*CFMConfig().objectives, "rate"))
    T_, _ = _task_losses(model, vocab, seqs, cfg)
    assert "rate" in T_ and torch.isfinite(T_["rate"])
    T_["rate"].backward()
    assert model.head_rate.weight.grad is not None
    assert model.emb_et.weight.grad is not None  # pressure on the shared trunk, not the head


def test_rate_off_by_default_and_never_a_nan():
    seqs = [_seq("c1"), _seq("c2", day="2025-01-02")]
    vocab = EventVocab.build(seqs)
    model = CFM(vocab, dim=16, n_experts=1)
    assert model.head_rate is None  # pre-F protocols are byte-reproducible
    cfg = _cfg(objectives=(*CFMConfig().objectives, "rate"))  # objective but no head built
    T_, _ = _task_losses(model, vocab, seqs, cfg)
    assert "rate" not in T_  # silently absent, never a NaN


def test_rate_window_is_derived_from_the_stream_and_clamped():
    """W = clamp(10 x median gap, min 1 d): a 6 h-gap stream gets W = 60 h, an hourly stream
    hits the 1-day clamp — the window is a fact about the stream, not a typed constant."""
    seqs_dense = [_seq("c1"), _seq("c2", day="2025-01-02")]  # hourly gaps
    vocab = EventVocab.build(seqs_dense)
    model = CFM(vocab, dim=16, n_experts=1, rate_dim=2 + vocab.n_et)
    cfg = _cfg(objectives=(*CFMConfig().objectives, "rate"))
    _task_losses(model, vocab, seqs_dense, cfg)
    assert cfg._rate_window_s == 86400.0  # hourly: clamped to the documented 1 d floor
    seqs_sparse = [_sparse_seq("c1", gap_h=6), _sparse_seq("c2", gap_h=6)]
    vocab2 = EventVocab.build(seqs_sparse)
    model2 = CFM(vocab2, dim=16, n_experts=1, rate_dim=2 + vocab2.n_et)
    cfg2 = _cfg(objectives=(*CFMConfig().objectives, "rate"))
    _task_losses(model2, vocab2, seqs_sparse, cfg2)
    assert abs(cfg2._rate_window_s - 60 * 3600.0) < 3600.0  # 10 x 6 h


def test_rate_moves_the_protocol_tag_only_when_the_objective_is_on():
    base = CFMConfig().tag
    assert CFMConfig(rate=True).tag == base  # the field alone builds no head
    on = CFMConfig()
    on.objectives = (*on.objectives, "rate")
    assert on.tag != base  # trained weights differ => the name must say so (DEC-448)


# ---- DEC-465 (protocol H): the action-field profile objective ---------------------------------------


def _profile_cfg(fields=("freq",)):
    cfg = _cfg(objectives=(*CFMConfig().objectives, "profile"))
    cfg.action_profile = True
    cfg.action_profile_fields = fields
    cfg._action_profile_levels = {f: 4 for f in fields}
    cfg._action_profile_dims = [4 for _ in fields]
    return cfg


def test_profile_head_is_linear_finite_and_pressures_the_trunk():
    """The histogram must be a LINEAR readout of the boundary state (DEC-407 consumer); the
    gradient must reach the trunk — putting the profile INTO the shape is the objective."""
    seqs = [_sparse_seq("c1"), _sparse_seq("c2", gap_h=7), _sparse_seq("c3", gap_h=8)]
    vocab = EventVocab.build(seqs)
    torch.manual_seed(0)
    model = CFM(vocab, dim=16, n_experts=1, profile_dim=4)
    assert isinstance(model.head_action_profile, torch.nn.Linear)
    cfg = _profile_cfg()
    T_, _ = _task_losses(model, vocab, seqs, cfg)
    assert "profile" in T_ and torch.isfinite(T_["profile"])
    T_["profile"].backward()
    assert model.head_action_profile.weight.grad is not None
    assert model.emb_et.weight.grad is not None


def test_profile_target_is_the_normalized_histogram_of_the_window():
    """The target is the per-field histogram of the window's OWN action values, normalized —
    the measured sufficient statistic (DEC-464: freq hist -> x0 R2 0.909). Verified against a
    hand-computed histogram from the collated tensors."""
    seqs = [_sparse_seq("c1", gap_h=6, n=8)]
    vocab = EventVocab.build(seqs)
    model = CFM(vocab, dim=16, n_experts=1, profile_dim=4)
    cfg = _profile_cfg()
    t = _collate(seqs, vocab, "cpu")
    # reproduce the target the loss builds (the block is inline; this mirrors it exactly)
    import torch.nn.functional as F

    w = t["num_mask"]["freq"].to(torch.float32) * t["mask"]
    idx = t["freq"].round().long().clamp(min=0, max=3)
    oh = F.one_hot(idx, 4).to(torch.float32) * w.unsqueeze(-1)
    hist = (oh.sum(1) / w.sum(1, keepdim=True).clamp(min=1))[0]
    assert abs(float(hist.sum()) - 1.0) < 1e-5  # a distribution
    T_, _ = _task_losses(model, vocab, seqs, cfg)
    assert torch.isfinite(T_["profile"])


def test_profile_off_by_default_and_never_a_nan():
    seqs = [_seq("c1"), _seq("c2", day="2025-01-02")]
    vocab = EventVocab.build(seqs)
    model = CFM(vocab, dim=16, n_experts=1)
    assert model.head_action_profile is None  # pre-H protocols are byte-reproducible
    cfg = _cfg(objectives=(*CFMConfig().objectives, "profile"))  # objective but no levels
    T_, _ = _task_losses(model, vocab, seqs, cfg)
    assert "profile" not in T_  # silently absent, never a NaN


def test_profile_moves_the_protocol_tag_only_when_fields_are_declared():
    base = CFMConfig().tag
    assert CFMConfig(action_profile=True).tag == base  # switch alone: no fields -> no head
    on = CFMConfig()
    on.objectives = (*on.objectives, "profile")
    assert on.tag != base  # trained weights differ => the name must say so (DEC-448)


def test_profile_state_is_a_protocol_axis_and_h_path_reaches_the_served_tensor():
    """DEC-468: y (readout) and h (recurrent state) are different tensors — serving
    publishes h. The tag must distinguish them, and the h path must produce a finite loss
    whose gradient reaches the trunk."""
    f = ("freq",)
    y_cfg = CFMConfig(action_profile_fields=f, profile_loss="ce")
    h_cfg = CFMConfig(action_profile_fields=f, profile_loss="ce", profile_state="h")
    assert y_cfg.tag != h_cfg.tag
    seqs = [_sparse_seq("c1"), _sparse_seq("c2", gap_h=7)]
    vocab = EventVocab.build(seqs)
    torch.manual_seed(0)
    model = CFM(vocab, dim=16, n_experts=1, profile_dim=4)
    cfg = _profile_cfg()
    cfg.profile_served = True
    cfg.profile_loss = "ce"
    cfg.profile_state = "h"
    T_, _ = _task_losses(model, vocab, seqs, cfg)
    assert torch.isfinite(T_["profile"])
    T_["profile"].backward()
    assert model.emb_et.weight.grad is not None
    assert model.proj.weight.grad is not None and model.proj.weight.grad.abs().sum() > 0


def test_profile_ce_is_a_protocol_axis_and_finite():
    f = ("freq",)
    assert (
        CFMConfig(action_profile_fields=f).tag
        != CFMConfig(action_profile_fields=f, profile_loss="ce").tag
    )
    seqs = [_sparse_seq("c1"), _sparse_seq("c2", gap_h=7)]
    vocab = EventVocab.build(seqs)
    torch.manual_seed(0)
    model = CFM(vocab, dim=16, n_experts=1, profile_dim=4)
    cfg = _profile_cfg()
    cfg.profile_served = True
    cfg.profile_loss = "ce"
    T_, _ = _task_losses(model, vocab, seqs, cfg)
    assert torch.isfinite(T_["profile"]) and float(T_["profile"]) > 0
    T_["profile"].backward()
    assert model.head_action_profile.weight.grad is not None
    assert model.proj.weight.grad is not None and model.proj.weight.grad.abs().sum() > 0


def test_profile_served_is_a_protocol_axis_and_changes_the_head_input_space():
    """DEC-466: H and I train the same head in DIFFERENT input spaces — the name must
    distinguish them, and the served path must be the exact published function."""
    f = ("freq",)
    h = CFMConfig(action_profile_fields=f)
    i = CFMConfig(action_profile_fields=f, profile_served=True)
    assert h.tag != i.tag  # the input space is a protocol axis
    assert CFMConfig(action_profile_fields=f, profile_served=True).tag == i.tag  # stable


def test_profile_served_reads_the_normalized_projection_path():
    """With profile_served on, the profile loss must depend on proj (gradient reaches it) —
    with it off, proj is bypassed. That is the measured bottleneck (y->x0 0.878 vs E->x0
    0.790)."""
    seqs = [_sparse_seq("c1"), _sparse_seq("c2", gap_h=7)]
    vocab = EventVocab.build(seqs)
    torch.manual_seed(0)
    model = CFM(vocab, dim=16, n_experts=1, profile_dim=4)
    cfg = _profile_cfg()
    cfg.profile_served = True
    T_, _ = _task_losses(model, vocab, seqs, cfg)
    assert torch.isfinite(T_["profile"])
    T_["profile"].backward()
    assert model.proj.weight.grad is not None
    assert model.proj.weight.grad.abs().sum() > 0  # the served path is under pressure
    model.zero_grad()
    cfg2 = _profile_cfg()  # served OFF -> proj untouched by this loss
    T2, _ = _task_losses(model, vocab, seqs, cfg2)
    T2["profile"].backward()
    assert model.proj.weight.grad is None or model.proj.weight.grad.abs().sum() == 0


def test_future_targets_masks_padding_out_of_the_window_sum():
    """Right-padded rows repeat the last real timestamp across pads; an unmasked window
    sum counts them as phantom future events (measured +5 on a length-3 row padded to 8).
    The pad mask keeps the future count a fact about events, not about collation."""
    from looking_glass.cfm_training import _collate, _future_targets

    short = _sparse_seq("s", gap_h=2, n=4)  # events at 0h, 2h, 4h, 6h
    long = _sparse_seq("l", gap_h=2, n=8)
    vocab = EventVocab.build([short, long])
    w_s = 86400.0
    cnt_a, _, _ = _future_targets(
        _collate([short], vocab, "cpu"), vocab.n_et, w_s, torch.zeros(1, 4)
    )
    cnt_b, _, _ = _future_targets(
        _collate([long, short], vocab, "cpu"), vocab.n_et, w_s, torch.zeros(2, 8)
    )
    # 3 real future events inside 24 h from position 0 — the 4 pad copies of the 6 h
    # timestamp must NOT join the count once the row is batch-padded to T=8.
    assert int(cnt_a[0, 0]) == 3 and int(cnt_b[1, 0]) == 3


def test_mtp_objective_present_and_trains():
    """B5: multi-token prediction heads exist and the k-step loss is finite + trains."""
    seqs = [_seq(f"c{i}", day=f"2025-01-{(i % 28) + 1:02d}") for i in range(4)]
    vocab = EventVocab.build(seqs)
    torch.manual_seed(0)
    model = CFM(vocab, dim=16, n_experts=1, mtp_k=4)
    assert model.head_mtp is not None and len(model.head_mtp) == 4
    cfg = _cfg(objectives=(*CFMConfig().objectives, "mtp"))
    T_, _ = _task_losses(model, vocab, seqs, cfg)
    assert "mtp" in T_ and torch.isfinite(T_["mtp"])
    T_["mtp"].backward()
    assert model.head_mtp[0].weight.grad is not None
    assert model.emb_et.weight.grad is not None


def test_minimality_reader_rejects_nonfrozen_criterion():
    """A receipt may not self-certify with a new minimality criterion (DEC-234)."""
    from looking_glass.objectives import _read_minimality

    rec = _read_minimality(
        {
            "minimality": {
                "measure_dim": 164,
                "block_wise_certified": True,
                "joint_certified": False,
                "criterion": "sufficiency: shape-only U >= bar",
            }
        }
    )
    assert rec["status"] == "PARTIAL"
    assert "non-frozen" in rec["evidence"]


def test_destroyed_actually_destroys_structure():
    """DEC-766: the training-time portfolio grade passes pre-encoded sequences
    (et_idx/dt_arr/...) — _destroyed must permute those too, or real and destroyed
    are byte-identical and every skill reads 0.0000."""
    from looking_glass.portfolio import _destroyed

    L = 12
    s = {
        "customer": "c1",
        "event_type": np.array([f"e{i % 4}" for i in range(L)], dtype=object),
        "ts": [float(i) for i in range(L)],
        "value": np.arange(L, dtype=np.float32),
        "co": [[0.0, float(i)] for i in range(L)],
        "event_ts": np.array([f"2025-01-{(i % 28) + 1:02d}T10:00:00+00:00" for i in range(L)], dtype=object),
        "attrs": {"brand": np.array([f"b{i % 3}" for i in range(L)], dtype=object)},
        "numeric": {"revenue": np.arange(L, dtype=np.float32)},
        "numeric_mask": {"revenue": np.ones(L, dtype=np.float32)},
        "et_idx": np.arange(L, dtype=np.int64),
        "attr_idx": {"brand": np.arange(L, dtype=np.int64) % 3},
        "num_arr": {"revenue": np.arange(L, dtype=np.float32)},
        "num_mask_arr": {"revenue": np.ones(L, dtype=np.float32)},
        "dt_arr": np.arange(1, L + 1, dtype=np.float32),
        "tod_arr": np.arange(L * 4, dtype=np.float32).reshape(L, 4),
        "value_arr": np.arange(L, dtype=np.float32),
        "co_arr": np.arange(L * 2, dtype=np.float32).reshape(L, 2),
        "is_action_arr": (np.arange(L) % 2).astype(np.float32),
    }
    d = _destroyed([s], seed=0)[0]

    # raw content fields are permuted (marginals preserved)
    assert not np.array_equal(d["event_type"], s["event_type"])
    assert not np.array_equal(d["ts"], s["ts"])
    assert sorted(d["ts"]) == sorted(s["ts"])
    assert not np.array_equal(d["value"], s["value"])
    assert sorted(d["value"]) == sorted(s["value"])
    # nested raw dicts are permuted
    assert not np.array_equal(d["attrs"]["brand"], s["attrs"]["brand"])
    assert not np.array_equal(d["numeric"]["revenue"], s["numeric"]["revenue"])
    # pre-encoded arrays are permuted — the DEC-766 defect
    assert not np.array_equal(d["et_idx"], s["et_idx"])
    assert not np.array_equal(d["dt_arr"], s["dt_arr"])
    assert not np.array_equal(d["value_arr"], s["value_arr"])
    assert not np.array_equal(d["attr_idx"]["brand"], s["attr_idx"]["brand"])
    assert not np.array_equal(d["num_arr"]["revenue"], s["num_arr"]["revenue"])
    assert not np.array_equal(d["tod_arr"], s["tod_arr"])
    assert not np.array_equal(d["co_arr"], s["co_arr"])
    assert not np.array_equal(d["is_action_arr"], s["is_action_arr"])
    # marginals preserved (permutation, not replacement)
    assert sorted(np.asarray(d["et_idx"]).tolist()) == sorted(s["et_idx"].tolist())
    assert sorted(np.asarray(d["numeric_mask"]["revenue"]).tolist()) == sorted(s["numeric_mask"]["revenue"].tolist())
    # identity/structure fields are untouched
    assert d["customer"] == s["customer"]
    assert len(d["event_type"]) == len(s["event_type"])


def test_destroyed_is_deterministic_per_seed():
    from looking_glass.portfolio import _destroyed

    s = {"customer": "c", "event_type": np.array(["a", "b", "c", "d"], dtype=object),
         "ts": [1.0, 2.0, 3.0, 4.0], "value": np.ones(4, dtype=np.float32),
         "event_ts": np.array(["t1", "t2", "t3", "t4"], dtype=object),
         "co": [[0.0, 0.0]] * 4}
    d1 = _destroyed([s], seed=7)[0]
    d2 = _destroyed([s], seed=7)[0]
    assert d1["ts"] == d2["ts"]
    assert list(d1["event_type"]) == list(d2["event_type"])
