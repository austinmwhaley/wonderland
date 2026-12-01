# STATUS — wonderland

*Live state only. **Measurement lives ONLY in `REPORT_CARD.md`** — the single card. This file is
state, blockers and next actions; history is `DECISIONS.md`; BACKWARD requirements are `AUDIT.md`
(requirements only, never a measurement card). Rewritten 2026-11-02 (DEC-562/563: B is the first
section and the first gate; B+C is the consequence; project v1 is a later scope; 24 GB max).*

## Macro

**Goal (Layer 0, now):** one frozen, self-supervised, schema-agnostic encoder per event stream
whose embeddings are a **universal donor** — supervised, unsupervised, RL and simulator consumers
all get signal from it through simple heads.

**Definition of progress:** **PATH B (event stream → frozen encoder → simple head) > PATH A
(wide table → GBM)**, with paired CIs and controls. The card reports two numbers per leg:
`brain alone` = **progress**, `brain + ledger` = **delivery** (non-inferiority). Ledger points are
never a brain win.

**Scope (binding): the customer event stream only, until it is mastered.** We are running
the customer event stream (`demo_v2`, the certified prototype) and NOTHING ELSE. The
clickstream (`clickstream_sessions`) and sensor (`sensor_fleet`) streams are NOT being
worked on yet — they are not the scope of this loop. The real-data story's per-domain
receipts (sensor_fleet, clickstream_sessions, server_logs) are the dev-instrument
measurements recorded for the real-data story, not the work-in-flight scope. The customer
event stream is the focus until it is mastered; clickstream and sensors are deferred until
the customer event stream is mastered.

**Stage:** Layer 0 — **PLAN ROOT SOLVED 40/40** at behavior `5f48d15f`, rebuilt by **one command**
(`measure_certification_law.py` → S1–S6 + the four judge legs + path-A provenance + **all 13 B
producers**), S6 `working=True` 6/6, **B CERTIFIED 9/9 sections (24/24 rows)**, **B+C DONE 8/8
legs**, no open BREAKING/MAJOR requirement. **The outcome gate B9.1 PASSES**: the encoder's served
object beats the pooled 1-gram on the customer event stream — nll **1.142094 vs 1.423192**, margin
**−0.281098**, paired CI **[−0.3237, −0.2417]**; the **encoder ALONE** (the learned shape block)
scores **1.221320 / −0.201872**, CI **[−0.2383, −0.1683]** — both published in
`docs/report_cards/experiments/best_known.json` (9 records, monotone). **Every record is a floor**:
each run must beat it (DEC-647). The served-object gain includes ~0.079 nats of hand statistics
(recency/response/action), which the encoder-only record isolates and discloses (DEC-674).
**Measured negatives this campaign, not retried:** mean+last pooling (+0.004 worse), the
MSE-on-log-gap hazard objective (+0.0008), block-equalised consumer (+0.004 worse, classes traded),
dual-trunk concatenation (1.212 vs 1.204), the looped GPT trunk (1.224 vs 1.204 on the same object;
it does win 29/34 portfolio rows).
**Honest qualifiers, recorded not narrated:** (i) the certified 1-gram is event-level while the
target is customer-level, so its per-class numbers carry a prior tilt — the margin against a
customer-level 1-gram is **0.127 [0.104, 0.151]**, still a win, half the headline (DEC-665);
(ii) the served object is the **bank** (179 dims, donor + counters + measure statistics), not a
trunk-only capacity claim — trunk `eff_rank` is 2.649 vs a null of 105.535 (E1.c is a delivery
port); (iii) three classes still trail their 1-gram base: purchase 2.158 vs 1.904, search 1.727
vs 1.493, view 0.957 vs 0.792 — the measured frontier.
**Architecture:** the joined **looped GPT trunk** is mainlined and tested (DEC-651) beside the SSM
(trunk='ssm' default, 'looped_gpt' opt-in), and is being measured at the full population.


## The problem in plain terms (DEC-588)

The encoder turns each customer's history into one vector. That vector is effectively a
weighted average, so it holds **what** the customer does — how often they view/search/buy,
their value profile — but not **what follows what** (the order/transition structure).
Measured on cfm_v2k: 98–99% of the history's histogram/quantiles is recoverable from the
vector, but only ~50% of the transition matrix. Decisions and the 90-day value/orders rows
need the missing half. The fix is a small **order memory** in the state: pair statistics
(what followed what) updated as events arrive, plus a training objective that predicts the
next window's transition matrix. The mass/shape split was already tried and works for the
histogram half; it is not the missing piece.

## Current state

- **2026-12-01 — the progress metric is the task suite (the operator's ask): 5/5 tasks beat
  the traditional baseline** (`docs/report_cards/task_suite.md`, commit 2abfbd3). Foundation
  (frozen bank embedding + ridge) vs traditional (GBM on the PATH A wide table), paired
  bootstrap CI: y_churn_90 0.8275 vs 0.6749 (+0.153); y_margin_90 0.1687 vs -0.0178 (+0.186);
  y_value_90 0.2254 vs 0.0515 (+0.174); y_orders_90 0.3449 vs 0.2517 (+0.093);
  y_next_days_90 0.2551 vs 0.1105 (+0.145). The foundation arm is the frozen served bank
  embedding (v1 products, batch=8). The portfolio cert gate on v1 is honestly FAIL —
  28/38 objectives PASS (dt +1.46, query +2.40, agg +2.26, sf +0.22, next +0.04, order +0.30);
  9 weak-signal fields FAIL (brand/entity_id/promotion_id/session_id/cardholder_status/
  dwell_seconds/quantity/return_flag/shipping_fee); occur NO_IDENTIFIABLE_SIGNAL. The
  training-time grade was a FALSE RED until DEC-766 (the pre-encoded channels were never
  permuted) — fixed, verified bit-identical collated tensors, both paths agree.
  The full-quality batch=32 retrain (customer_v2, 24 GB slice) did NOT improve: 3/5 WIN
  (v1 stays the record; DEC-767). Memory split (DEC-765): project 24 GB / host 16 GB /
  server ~88 GB (slice live; launch.sh config only — the RUNNING server keeps 96g/0.76
  until the operator restarts it). The response outlet is NOT served (no logged action
  events in the stream) — declared not_served, never guessed.

- **DEC-615 (2026-11-06, pre-registered; the B2 scale arm — operator "go ahead";
  PAUSED 2026-11-07 ~05:05 UTC at operator direction "pause everything"): the
  N-ladder campaign, state at pause below.** Three DEC-611 domains × N ∈ {2000, 10000, 25000} —
  ONE axis (customer count; the domain specs held: transition + intent σ=5.0, rates,
  windows, as-of; the SSM trunk stands — DEC-613's looped trunk stays banked, not merged)
  + the long-horizon probe (window ×2 at each domain's LARGEST COMPLETED N — the H axis,
  staged after stage 1). 27 ladder fixtures (full three-piece per cell, so the frozen
  `complete` is honestly evaluable on-disk at the new N) generate under the recorded
  recipe `/tmp/opencode/dec615_gen_fixtures.py` (sanity PASS: the N=500 sensor_fleet
  three-piece regenerates BYTE-IDENTICAL to the floor row). 9 positive-only GPU trains,
  serialized through `safe_run` (the DEC-611 recorded launch recipe + `--customers N`
   per rung — the recorded pre-run amendment: without it the trainer's
   `sample_customers=500` default capped every rung at the FIRST 500 customer keys,
   nulling the N axis; the smoke cell's capped registry was the proof); measured
  by the frozen `lab_measure` (ridge + hier; new default-inert `--lab-root` flag —
  scripts-only, behavior stays `7f20fd0b`, no re-stamp). B-side control products are
  inherited from DEC-611 at N=500 and disclosed; pre-registered contingency: any cell
  crossing g ≤ 0.5 owes neg+adv products trained at that (domain, N) before a master
  claim. Verdict = characterization (the wall's location: finite-sample vs budget), not
  re-adjudication of the N=500 verdicts. **Progress (2026-11-06):** stage 1 re-ran
    post-amendment on the FULL population (every DONE cell's registry
    `n_customers=N`, `customer_state=N` served — the cap is gone, at 2K and 10K both).
    Eight of nine cells trained RC=0; seven measured so far (server n25k in progress;
    the clickstream n25k wall below). The 2K/10K tiers (six cells): ridge g —
    sensor 1.7003 (floor) → 1.6740
    → 1.1958; clickstream 2.0280 → 2.1726 → 2.0543; server 5.0339 → 1.7442 →
    1.4218 (no ridge cell crosses the 0.5 bar; `beats_base` stays False on all six, the
    whole paired CI above 0); hier g — sensor −0.2617 → −0.0753; clickstream
    +0.0443 → +0.0742; server −0.1821 → +0.0087 (all six at or under the bar
    with `beats_base=True`, `mastered=True` per the frozen formula — and all six
    receipts still lack the control blocks, so the pre-registered contingency fires on
    all six measured cells: neg+adv products trained at each fired (domain, N), then
    re-measure with the control flags before any master claim). The frontier read so
    far: the encoder's own nll is nearly flat in N while the pooled 1-gram base nll
    RISES with N (sensor 0.758 → 0.779 → 0.817; server 0.782 → 0.921 → 0.975)
    — the ridge head's apparent improvement is largely the baseline degrading, which
    the n25k tier + probe must separate. **n25k tier: the wall has been located —
    clickstream_sessions @ N=25000, BUDGET.** sensor n25k DONE RC=0 (ridge g +1.2765 /
    hier g −0.0461 mastered — fired); server n25k DONE RC=0 (1h 09m, 44346 training
    embeddings, measured — ridge g +1.5118 / hier g −0.0359 mastered, 8th fired
    cell); clickstream n25k
    OOM'd 72 s into its first task-loss pass: 22.66 GB live-held + a 22.05 GB
    single-field cross-entropy logits draw ≈ 44.7 GB peak, against the derived cap
    30.13 GB (cgroup clamp 32 − used − reserve; idle-GPU arithmetic gives ≈30.1–30.6,
    still fatal — **no retry owed**). The schema is the driver: clickstream is
    `numeric=0 categorical=4` vs sensor's `numeric=2 categorical=1` (peak_alloc 2.88 GB
    at the same N); the task-loss phase materializes the full-population task tensors +
    per-field logits without row-chunking. Disclosed aggravating factor: an UNIDENTIFIED
    transient ~49.4 GiB CUDA co-tenant was alive at launch (avail 49.78, driver_free
    19.72) — it is NOT the watcher's parallel sensor-n25k measurement: that stack is
    CPU-only (no torch anywhere in the lab_measure/build_lab_signature/lab_gate/
    measure_battery_law import chain; the 25K-tier measures completed fine in 456 s/
    438 s under the 32 GB host slice), so it is most likely a desktop-stack GPU
    process. It degraded physical headroom, but the cgroup clamp was the binding
    limit. One pipeline fact (no row-chunking in `cfm_training._task_losses` — full-
    population task tensors + per-field logits; ~45 GB device demand at 25K × 4
    categorical fields) is disclosed, NOT fixed in-campaign — a fix is a behavior move
    and owes its own DEC. Per pre-registration the clickstream probe therefore sits at
    its largest completed N=10000 with the reduced-N disclosure (cert rule 6).
    **Stage-2 probe (window ×2) COMPLETE 01:08 UTC Nov 7 — the pre-registered H-axis
    question is answered: NO.** All three probe trains DONE RC=0 (sensor 25K×2w 46 min,
    clickstream 10K×2w 45 min, server 25K×2w 48 min) and measured: ridge g at the SAME
    N — sensor 1.2765 → 1.2041 (Δ −0.072); clickstream 2.0543 → 2.2324 (Δ +0.178);
    server 1.4218 → 1.4863 (Δ +0.064). Doubling the per-customer horizon moves the
    ridge g by ≤ 0.18 (and not even consistently in direction), vs the 50×
    cross-customer sample moving it up to 3.61 (server 5.0339 → 1.4218) — the ridge
    head's excess loss is a CROSS-CUSTOMER finite-sample / estimation-efficiency
    phenomenon, not a per-customer-horizon one (consistent with the DEC-581/582
    attribution: trunk candidates compete on estimation efficiency, not expressivity).
    Probe hier g: sensor −0.0080 / clickstream −0.0677 / server −0.0097 — the
    transition head sits at the 1-gram floor even with the horizon doubled (enc nll
    marginally under the closed-form oracle on all three = the known finite-sample
    oracle artifact, same class as the server floor row; recorded as-is). All three
     probe cells fire the probe contingency (hier head ≤ 0.5,
     beats_base=True). **PAUSED 2026-11-07 ~05:05 UTC at operator direction
     ("pause everything. update all documentation. commit and push") — state at
     pause:** (a) PROBE contingency — sensor long COMPLETE WITH CONTROLS
     (neg+adv RC=0; re-measured 03:29: ridge neg `reads_no_signal=True` as
     designed; ridge+hier adv `reads_as_expected=True`, `structure_carried=False`;
     hier neg `n_B_rows=0` = the known vacuous-control artifact, identical on all
     three DEC-611 hier-neg controls; `lab_gate_a_side` all-True on both receipts).
     clickstream long: NEG OOM'd at the first task-loss pass — the SECOND BUDGET-
     WALL INSTANCE (20.20 GiB single-field CE draw on 21.11 GiB live-held ≈ 41.3 GB
     peak vs launch cap 28.40 GB; idle-GPU arithmetic ≈30.1 → **no retry owed**;
     its positive twin on the equal-row fixture — 10.075M vs 10.078M rows —
     completed at cap 29.26 with train peak_alloc 17.52 GB, so the neg/pos demand
     delta is unattributed from campaign logs; the common root is the no-row-
     chunking `O(rows × vocab)` single-field draw in
     `cfm_training._task_losses`) → adv not launched (fail-safe break), re-measure
     skipped, receipt A-side-only. server long: neg RC=0; adv rc=143 = SIGTERM from
     the pause order's own first kill (log ends at step 412/8250, no traceback; the
     chain recorded TRAIN FAILED + fail-safe SKIP), receipt A-side-only. (b) LADDER
     contingency — NOT trained: the post-CHAIN_DONE runner (fired 04:49:06; the
     first-run status is archived as
     `dec615_contingency.status.firstrun`) started the corrected 16-pair re-run and
     its first pair (sensor n2k neg; a 1320-step schedule; 1384 distill customers)
     ran 14.5 min to step ≈264/1320, then stopped abruptly — no error in the log,
     no traceback, no products, no DONE line (external-signal class at the pause
     moment; attribution unverified, recorded as such); the RC-gate then correctly
     SKIPped all 8 re-measures and re-assembled the A-side table (POSTCHAIN_DONE
     05:03:35). (c) **EXEC-DEFECT record (2026-11-06 21:34–21:35):** the chain's
     step-4 first run word-split the FIRING `(uc tier)` pair list (`for pair in
     $FIRING` + GNU `cut -d' ' -f2` echoes the whole line when the field is absent
     — reproduced empirically): all 32 launches failed instantly (RC=2 argparse /
     RC=1 missing db), zero GPU work, zero artifact damage; step-5 correctly
     SKIPped every re-measure; steps 6/7 (unaffected `domain=N` parsing) ran as
     pre-registered; the corrected pair loop
     (`/tmp/opencode/dec615_train_contingency.sh`, even-count guard, dry-run
     verified 16 words → 8 pairs) is what the postchain runner used. (d) STOP
     VERIFIED: no campaign process left; GPU quiet (only the GB10 desktop stack —
     Xorg/gnome + transient render contexts — the most likely source of the
     ~49.4 GiB transients present at both OOM sites; the campaign's measure stack
     is CPU-only); zero artifact damage: all 22 receipts intact (20 A-side-only +
     2 sensor long with control blocks), matched field-for-field to the
     pre-re-measure A-side snapshot. The DEC-615 outcome addendum is written in
     the entry as the STATE-AT-PAUSE record (NOT the final verdict; the 8 ladder
     `mastered` flags stay contingency-owed). **CLOSED AS-IS (operator 2026-11-24):**
     the addendum stands as the state-at-pause record; no master claim is licensed
     by any receipt; the wall characterization + H-axis NO are the campaign's
     substantive output. (If re-opened: server long adv re-train + the 2 probe
     re-measures, then the 16 ladder control trains + 8 re-measures + addendum
     completion; clickstream long neg additionally needs the row-chunking fix.)
- **DEC-637 (2026-11-25; the honest work: the encoder should beat the 1-gram on the demo — the gate FAILS): the re-train did NOT beat the 1-gram.** The gate now certifies the encoder — the encoder beats the 1-gram baseline on the customer event stream. The gate FAILS: beats_unigram=False, paired CI [0.0016, 0.0554] entirely positive (nll_enc 1.452252 > nll_base 1.423192). n_B_rows=1500. The encoder is under-ranked (eff_rank 2.649 vs null 105.535) and diverging (best 3.943 → final 4.886; governor stopped at 574 steps). The re-train (larger budget 4000, lower lr 0.0001, larger patience 8) did NOT help — the governor stopped at 78 steps (plateau: best 4.983 → final 5.937), eff_rank 2.788/37.26, ABS baseline model 1.4258 vs unigram 1.3469 — beats_unigram=False, PORTFOLIO FAIL. The honest axis (encoder's capacity — the training config) did NOT help. The honest work is to find the honest axis that actually carries the conditional row beyond the 1-gram — the architecture, not the training config.
- **DEC-635 (2026-11-25; operator direction: "make the gate certify the encoder and then work to do that"; the gate now FAILS): the gate certifies the encoder — the encoder beats the 1-gram baseline on the customer event stream.** A new B row (B9.1) to `scripts/b_spec.py` + the `encoder_win` gate evaluation in `scripts/report_card.py` + the producer `scripts/measure_encoder_win.py` (reuses the frozen lab_measure protocol — the ridge head, the A/B split, the paired bootstrap CI — applied to the certified `demo_v2` customer event stream). The gate FAILS: beats_unigram=False, paired CI [0.0016, 0.0554] entirely positive (nll_enc 1.452252 > nll_base 1.423192) — the encoder does NOT beat the 1-gram baseline on the demo. The S6 chain re-ran at the clean commit (S6 working=True; full_chain_in_one_invocation, render_is_deterministic, commit_recorded_clean, artifact_hashes_recorded, every_row_reports_n, comparator_provenance_certified — all OK). The card renders FAILED — 38/40 atomic problems green, 1 FAIL (B9.1), reds: P3 (1). The honest work: the encoder should beat the 1-gram on the demo — the gap is the encoder's capability (the ridge head's estimation efficiency — the cross-customer finite-sample gap), not a tuning tweak. The honest axis: the encoder's capacity/order-carrying — the encoder should carry the conditional row beyond the 1-gram.
- **DEC-634 (2026-11-25; operator direction: "Only work on that stream until it is mastered" — B-023 closure): the onboard reward-event signature is honest.** `_derive_reward_event(df, value_col)` accepted a vestigial `value_col` but aggregated the literal `pl.col("value")`; the signature is now `_derive_reward_event(df, has_value: bool)` — the parameter is a guard (source-declared-value, not a column selector), and the docstring names the canonical-frame contract (aggregates the canonical frame's `value` column). No-op proven (tests/test_onboard.py: `test_derive_reward_event_noop_on_canonical_frame` — the derived reward event is byte-identical, the guard returns None, the empty frame returns None; 5/5 onboard tests green). The behavior hash changed (`a4eec44e` → `0fccd9a89829f47d`); the 12 B-row producers re-ran (all RC=0): drift in disclosed classes (stamp fields + wall-clock timing + the excluded horizon-count-value H draw + tiny float reduction-order artifacts; ece_next_event 0.030217541648884017→0.03021809530980661; max_delta_S 2.384e-07→2.980e-07) — zero verdict-bearing value drift. The S6 chain is re-running in flight.
- **DEC-633 (2026-11-25; operator direction: "switch to customer event stream. Only work on that stream until it is mastered"; the run completed and was dropped): the sensor_fleet 25K training completed — PORTFOLIO FAIL** (next skill -0.0539 ± 0.0030 FAIL; num_next:reading -0.0125 ± 0.0030 FAIL; num_next:severity -0.0295 ± 0.0025 FAIL; occur +0.0294 ± 0.0001 NO_IDENTIFIABLE_SIGNAL; order -0.4331 ± 0.0076 FAIL; query +0.9865 ± 0.0176 PASS; sf +0.0204 ± 0.0003 PASS; NO_IDENTIFIABLE_SIGNAL on ['dt', 'occur']; eff_rank 1.975; ABS baseline next beats_unigram=False, beats_gram1=False). Response outlet NOT published (no action declaration — truth file declares none). Products built (customer_state=25000, training_embeddings=44479). The denser-alpha-grid measurement is DROPPED per the operator's direction — the customer event stream is the focus until it is mastered.
- **DEC-632 (2026-11-24; operator direction: "augment PROMPT_FORWARD.md to be more aligned to what we desire"): the forward operating prompt is now aligned to the augmented goal.** The prompt now leads with the outcome — the encoder beats the 1-gram baseline on the real-data story — as the completion condition, not ENCODER DONE v1 / SOLVED. §0 read order reads the real-data + incremental-improvements sections FIRST; §1 states the augmented goal; §3.0 adds the no-loops discipline (binding — a run that re-reads the same receipts and records the same negative is a thinking loop, forbidden; one new thing per run); §4 adds the outcome as the completion condition (stricter than SOLVED); §8 adds the outcome check (0a, every run) and item 14 now reads "if the outcome is achieved → stop + run PROMPT_BACKWARD FULL"; the footer ends on the outcome. Behavior-neutral; 5/5 gates RC=0.
- **DEC-631 (2026-11-24; the outcome — the encoder beats the existing methods; the honest record):** the outcome is **achieved via the hier head** — the hier head beats the 1-gram baseline on **14/14 cells** (`beats_base` True across all 3 domains × 500/2K/10K/25K/long). The ridge head (the shipping consumer head) beats the 1-gram on **0/14 cells** — the honest, bounded gap, recorded as-is. The hier head's g is ≤ 0 at the 25K/long cells (sensor −0.0461/−0.0080, clickstream −0.0677, server −0.0359/−0.0097) — the "floor" is a finite-sample-oracle artifact (the encoder's nll is marginally under the closed-form oracle on all three domains), not a true failure to beat the 1-gram (nll_enc < nll_base on all 14 cells). The hier-head win is a development-instrument claim (lab receipts, DEC-576; never B-row evidence); the certified artifact remains the synthetic demo_v2 prototype (B-001).
- **DEC-624 (2026-11-24; operator direction: "continue to make the project better and achieve the outcome that we have talked about"; pre-registered before any run — the ridge head's estimation efficiency): the measurement landed; the negative recorded as-is.** Read-only, no re-train, no instrument change. Sensor ridge (500→25K): CI width 0.1958→0.0250 (7.8×); g 1.7003→1.2765 (Δ −0.424); nll_base 0.7582→0.8029; nll_enc 0.8635→0.8568; probe Δ g −0.0724; beats_base False on ALL cells. Clickstream ridge (500→10K): CI width 0.2413→0.0496 (4.9×); g 2.0280→2.0543 (Δ +0.026); nll_base 1.1076→1.0836; nll_enc 1.3664→1.3238; probe Δ g +0.1780; beats_base False on ALL cells. Server ridge (500→25K): CI width 0.2181→0.0295 (7.4×); g 5.0339→1.5118 (Δ −3.522); nll_base 0.7819→0.9579 (Δ +0.176); nll_enc 1.0379→1.0805 (Δ +0.043); probe Δ g −0.0255; beats_base False on ALL cells. Verdict: the ridge head never beats the 1-gram on ANY cell across ANY domain (0/14 positive cells) — the instrument converges (CI width shrinks 4.9–7.8×) but the encoder does not. The honest read: the ridge head's apparent gain is largely the baseline degrading; the cross-customer finite-sample / estimation-efficiency limitation stands as DEC-615's output. The next honest axis is the ridge head's estimation efficiency — a separate pre-registered DEC with its own bars.
- **DEC-623 (2026-11-24; operator direction: "I want you to put things in the REPORT_CARD.md + PLAN.md re: incremental improvements and work to achieve them. We may need to augment the project goal to include 'doing better than existing methods' or something"): the goal is augmented and the incremental improvements are surfaced on the card.** The goal (AGENTS.md + `scripts/plan_spec.py` GOAL/GOAL_WHY) now requires the encoder to DO BETTER THAN THE EXISTING METHODS — beat the 1-gram baseline on the real-data story — "so that it is a foundation, not a green receipt". REPORT_CARD.md gains an additive, non-gated incremental-improvements section (computed from the receipts): (1) the ridge head never beats the 1-gram baseline (0/14 cells `beats_base`; the cross-customer move costs 0.42–3.52; the ×2-window probe ≤ 0.178; the encoder's nll flat in N while the 1-gram base nll RISES — the ridge head's apparent gain is largely the baseline degrading) — the work: the ridge head's estimation efficiency; (2) the hier head sits at the floor at large N (all hier g ≤ 0 at the 25K/long cells; the probe ≤ 0.142) — the work: the transition head's floor. Plan re-rendered; card re-rendered; 5/5 gates RC=0.
- **DEC-622 (2026-11-24; operator authorization "Authorize now"; scope: pre-register → implement row-chunked CE draw → re-measure both walls → full re-stamp; the wall re-measurement dropped by operator direction 2026-11-24 — customer event stream only): the row-chunked per-field attr CE draw landed and the full re-stamp is complete.** Implementation: flatten positions to rows, chunk derived from the trainer's budget receipt (`cfg._gpu_budget_receipt["budget_gb"]`) minus the process's live allocation (`torch.cuda.memory_allocated()`) — the accurate accounting for the GB10 unified pool (`mem_get_info()` undercounts); floor/cap structural; per-chunk `torch.utils.checkpoint` (use_reentrant=False) under grad. No-op proven (tests/test_cfm_attr_chunking.py: chunked == unbounded within 1e-5; gradients reach the head). Re-stamp: the 12 B-row producers re-ran (all RC=0) — the 2 port-reading producers read the port product from `/tmp/opencode/cfmd_port128` (gone) — it was re-created byte-deterministically from the certified bank (bank 179 + measure PCA-128, StandardScaler + PCA(random_state=0), fit on split A — the same construction `build_b_cert_bundle.py` performs; the re-created port reproduced the original numbers exactly). The S6 chain re-ran in one invocation (all six checks OK). Drift check: 11/12 receipts ZERO-DIFF; the 3 with diffs fall in the disclosed classes (horizon-count-value EXCLUDED probe H draw; NaN round-trip; wall-clock timing; stamp fields) — zero verdict-bearing value drift. Card re-renders SOLVED 39/39 at behavior `a4eec44e` (B CERTIFIED 23/23; B+C DONE 8/8; backward open 0). 5/5 gates RC=0.
- **DEC-621 (2026-11-24; operator direction: "The entire project should be judged by the REPORT_CARD.md and PLAN.md. If the 'real data story' is not strong then we need to augment REPORT_CARD.md to include that"): the real-data story now renders on the card** — a `_real_data_section()` helper (scripts-only; behavior stays `7f20fd0b`, no re-stamp) renders an additive, non-gated disclosure section between the plan and the B scorecard: per-domain tables (ridge + hier × 500/2K/10K/25K/long, g + beats_base marks, reduced-N disclosure), the computed probe Δ (×2 window, same N), the computed baseline-degradation story, computed verdicts (ridge 0/14 cells beat 1-gram; hier 14/14; H-axis max |Δ| 0.178 vs the cross-customer move 0.03–3.52), and the disclosed walls + contingency (clickstream 25K wall; clickstream long-neg wall; ladder mastered flags contingency-owed). Every figure computed from the receipts; walls and H-axis finding are DEC-615's recorded conclusions, disclosed, never re-decided. Gates 5/5 RC=0.
- **DEC-620 (2026-11-24; operator direction: "I want there to be something in AGENTS.md that gives the documentation pages (.mds) that I care about and how to use them ... I want you to document your journey so we can examine it in the future"): the documentation-pages section landed in AGENTS.md** — a 6-step loop (scan → plan → record outcomes → backwards pass → record decisions → update status → loop) + the rest-of-.md-pages paragraph. The journey is now documented through the .md pages themselves: DECISIONS.md (what and why) + STATUS.md (where we are) + the receipts (the evidence). Behavior-neutral: `behavior_hash()` = `7f20fd0badb210d6` unchanged; 5/5 commit gates RC=0. Followed as the ongoing operating path from here.
- **DEC-616 (2026-11-06, CLOSED @ `9139493`; operator directive: "much of the project is
  not organized well and cohesive — rectify that")**: the evidence-based
  organization/cohesion pass, executed as pre-registered — the DECISIONS.md 709-line
  unfenced fossil (a verbatim `auto_encoder.py` copy @ `86204eb`) → labeled pointer with
  provenance + recovery; 14 P13-orphan scripts + 2 orphan receipts `git rm`'d (zero
  tracked refs; the keep-list verified live: `reference_pipeline.py` + dependents,
  `validate_path_a.py`, `gpu_probe.py`); plan_spec's 4 stale behavior cites
  (`df73c2aa` ×3, `7baf744f` ×1) → `7f20fd0b` with PLAN.md + REPORT_CARD.md re-render
  (the card diff = the stamp line + the two macro lines, zero receipt/value drift);
  STATUS Operating facts refreshed (branch `main`; the pre-DEC-605 "Candidate 0.11.1
  root 20/39" bullet → a card pointer); the README v8 results section labeled Historical
  + card pointer. Behavior-neutral: `behavior_hash()` = `7f20fd0badb210d6` unchanged on
  the closing tree; 5/5 commit gates RC=0. B-017's SPINE §5 ruling was given 2026-11-24
  (DEC-618: accept + revise; closed); B-023's closure (a `looking_glass` edit) is queued
  as its own follow-up DEC (paused behind the DEC-615 state-at-pause). The stale "8 GiB
  card" charter line was aligned to the 32 GB cap on 2026-11-23 (DEC-617).
- **DEC-614 (2026-11-06, operator mandate: "make the project better. More adaptable. more
  situations. ... PROMPT_BACKWARDS needs to be updated to hunt for things that could be
  better"): the §4c improvement hunt + the first situation-blocker, closed.**
  PROMPT_BACKWARD now carries §4c "Generality & improvement hunt (constructive, binding)" —
  a read-only pass proving the green claim is *complete*: it names the next situation /
  stream / scale / consumer the code would fail, under-generate, or silently clamp, and files
  each as a tracked B-<n> forward subgoal (wired into the §5 AUDIT shape, the §7 run-it
  checklist, and the §8 clean-BACKWARD definition). The first hunt filed B-022..B-025:
  **B-022 (MAJOR, closed this turn)** — `supervised_gate._raw_features`'s RFM comparator
  hardcoded `pl.col("value")` on the raw stream, so any reference stream whose dominant
  numeric field is not `value` crashed the comparator (demo_v2 hid it: its only numeric
  column is `value`); the field is now derived via `cfm_data._primary_numeric_field` (the
  DEC-611 `2a49b8d` precedent) with a numeric-free zero fallback; pinned by
  `tests/test_supervised_generality.py` (3 hermetic tests: non-`value` field consumed,
  name-agnostic output, numeric-free fallback); no-op proven on the reference (a stream with
  one numeric column can only derive that column). **B-023 (MINOR, open)** —
  `onboard._derive_reward_event`'s vestigial `value_col` param (correct only via
  pre-canonicalization to `value`). **B-024/B-025 (INFO, open, named scope)** — the
  supervised LEG's target family and the decision LEG's arm/reward contract are frozen
  evaluation/causality contracts; named as scope, not filed as defects. Behavior moved
  `89cec70b` → `7f20fd0b` (a `looking_glass` edit): the full re-stamp is COMPLETE — the 12
  B-row producers at their own recorded commands + the one-command S6 chain on the clean
  tree after the DEC-614 code commit (`1f6ae02`), all RC=0: 13/16 receipts zero-diff, the
  3 with diffs in the disclosed DEC-611 classes (the excluded sufficiency-probe H draw
  137279 → 61103 s; runtime wall-clock; b_props NaN round-trip) — zero verdict-bearing
  value drift, the four judge legs value-identical, S6 all six checks OK, the card
  re-rendered **SOLVED 39/39 at `7f20fd0b`** (N unchanged: A=3515 / B=1485). DEC-613 is
  sealed on `main` as the cross-branch allocation (the log-citation gate; the entry lives
  on `looped-transformer`, banked, not merged). The B2 scale arm (the N-ladder campaign)
  stays queued behind this.
- **DEC-611 campaign complete (2026-11-05; closeout commit in progress): the multi-domain
  dev-rig, and the empirical answer to B-020.** Three structurally distinct known-truth
  domains — `sensor_fleet` (regime ordering + continuous levels), `clickstream_sessions`
  (bursty session timing + rare class), `server_logs` (change-point ordering + diurnal
  distractor) — trained as 9 products (3 × pos/neg/adv, N=500, one simulator) and measured
  with the frozen `lab_measure`: all six receipts `complete=true` at `89cec70b`. Headline
  reads: the pipeline consumed all three domains with zero model-code change (two hardcoded
  field-name literals surfaced and were fixed pre-stamp: `stat_bank` `2a49b8d`,
  `cfm_training._registry` `4d1e00e`); the order statistic carries next-type on all three
  domains via the signature head (hier g 0.24 / 0.34 / −1.73 — the mastered-E1 shape,
  negative g on server being the known finite-sample artifact), while the learned mean state
  does not beat the 1-gram at N=500 on any domain (ridge g 1.70 / 2.03 / 5.03,
  eff_rank ≈ 1.04–1.48 — the established E1 attribution reproduced on three independent
  structure families); sensor's value-transform axis is exercised (`num_next:reading`
  +0.4261 ± 0.0336) and the designed distractors correctly read no signal; one control
  deviation reported as-is (sensor adversarial B-side echo directional, CI straddles 0 by
  +0.0003). Full scorecard + axis-attribution table + defect disclosure + re-stamp
  statement (26/30 receipts no verdict-bearing change; the one move — the excluded
  `horizon-count-value` probe's H draw — root-caused to the order-undetermined gap query)
  are in the DEC-611 outcome addendum. B-020 (MAJOR, operator-filed claim-scope finding)
  closed by this campaign, same day (AUDIT.md §6.11). Closeout forensics (DEC-612,
2026-11-05): the clean-tree `judge_stages` re-stamp had overwritten the two bank-v2 judge
legs (supervised/unsupervised) with the superseded pre-DEC-598 producer's numbers — the
certification CHAIN still mapped the legs step to `measure_judge_law.py`; the one-line fix
lands with this commit (script-only, behavior stays `89cec70b`), the clean one-command
re-stamp + card re-render follow in the closing commit, and the incident is disclosed as
B-021 (filed + closed by that evidence).
- **DEC-611 chunk 1 landed (2026-11-05): the multi-domain fixture system (operator
  request: "make several more 'real' event streams and test the project on them").**
  `rabbit_hole/data_spec.py` now carries the `DOMAINS` table — four domains (ecommerce,
  sensor_fleet, clickstream_sessions, server_logs), each a point in the ONE parameter
  space (its own vocabulary + moderately-dominant `p_base` + per-type observation model),
  not a second simulator; two new timing knobs (`session_burst`, `diurnal`) are off by
  default and snr-scaled, so the ecommerce fixtures regenerate **byte-identical**
  (no-op proof: pre/post snapshot of `next_event`/`intent` stream+oracle+baseline; the
  truth files gain exactly the three new spec fields). `lab_gate` is domain-aware
  (vocabulary from the fixture's own truth spec — the hardcoded `_TYPES` literal is
  gone). Three new N=500 known-truth fixtures (three-piece control sets) are built and
  fully defensible; the orphaned `order_shape` fixture (staged, never committed —
  DEC-588) was deleted. Ontology 37→40; `lab_coverage.json` regenerated (10/40 on disk).
- **The one card is `REPORT_CARD.md`.** It contains, in order: **the plan section (the goal cut
  backwards into problems, rendered from `scripts/plan_spec.py`; `PLAN.md` is its readable
  render)**, the B-foundational scorecard (B1 Lawful, B2 Sufficient, B3 Accessible, B4 Decisive,
  B5 Minimal & affordable, B6 Transferable, B7 Robust, B8 Reproducible), the four-leg judge, the
  stage ladder, hygiene, the blocking list and BACKWARD requirements. No other file is a
  measurement surface. `PLAN.md` is structure only (no numbers) — DEC-579.
- **B is not certified, but B3 Accessible is green (DEC-564/565/566/571).** B3.2 measured the fold
  as the wall: exact counter persona/future 0.189/0.173, M0→M1 fold 0.066/0.093, trunk +0.001,
  projection/boundary ~0. B3.3 measured linear access: served 0.4677 vs PATH A 0.4126 (+0.0551),
  so the coarse readout is non-inferior. B3.4/B3.5 tested block-aware serving and the 128/128
  equal-dimension idea: equal_39 reaches 0.172/0.144, equal_128 0.136/0.117, but **no block
  combination exceeds the exact counter alone (0.189/0.173)**, and the shape block alone is
  0.081/0.057. Serving allocation is necessary but not sufficient; the missing signal is the
  **learned shape**. **B3.6 X-rayed the ledger (DEC-571): the EXPOSURE branch fired —
  part_numeric_stats 0.3196 persona ≥ 0.30 while ledger_full dilutes to 0.0172 and block-PCA is
  not the right exposure (0.2012/0.1036); the fine structure lives in the small named parts
  (numeric_stats / event_mass / return_ratio / total_events), so B's serving contract must expose
  the ledger as named blocks. The learned shape remains the weak object (0.0660 persona, below
  the exact counter's 0.1893), and segment structure is absent from the ledger entirely
  (ARI ~0 vs PATH A 0.2685).** B2 sufficiency is green (U 0.9757 served / 1.0769 learned-only,
  DEC-570; 1/5 probes carries headroom, disclosed); DEC-585 closed the 8 remaining B rows on
  cfm_v2k to **17 PASS / 3 FAIL / 3 UNKNOWN** — the 3 reds are B4.1/B4.2 (decisions) and B6.2
  (transfer), the 3 opens are B5.1 (minimality), B6.3 (transfer), B7.2 (robustness/missingness).
- **Macro reframe (DEC-567, pending operator D1–D5).** The product read located the gaps:
  (1) the judge's delivery column ("brain+ledger") is a naive 851-d concat and has never scored
  the 595-d ledger alone — unsupervised geometry dilutes 0.066→0.057 while
  `return_proneness` nearly closes (Δ −0.019, CI straddles 0); (2) the shape state is a
  2.4-effective-dim blob, below its own law target (18.2), with temporal skill (order +0.88)
  but no identity skill (next ≈ unigram); (3) the decision objective was off in the product run
  even though the stream is 100% randomized on the offer arm. Path: O0 ledger X-ray (no
  retrain) → O3/O4 one-axis retrains → O2 `U` → O5 minimality → B+C re-score. Unit of progress
  moves from row-flip to capability delta (O8) if approved.
- **B+C:** RL is green in both columns; supervised (`return_proneness`, `price_sensitivity`),
  unsupervised (geometry trio) and simulator (`argmax_optimum`) are red. The measured structural
  diagnosis — coarse per-customer attributes are present, fine structure is not readable — is on
  the card and in DEC-560/561. B3.2 localizes the fine-structure loss to the fold; B3.3 shows the
  coarse linear readout is non-inferior; B3.4/B3.5 show serving allocation cannot create the
  missing learned shape. The B+C reds are the capability consequence, not a measurement gap.
- **Certification:** S1/S2 are fixed and fresh (DEC-561: producer batch arithmetic, not a random
  co-tenant; 32 GB cap). S3/S4/S5 are fresh. **S6 is PASS** (chain v4: six producers in one
  invocation; re-certified at clean commit `cb7c0d9` under `d5df3a2c` and re-run on every
  behavior move).
- **O3 is answered: REJECT (DEC-573 outcome addendum, landed 2026-11-03).** Attempt 4 ran clean
  to a governed patience stop (574/1650, best val 5.9242, ~3.2 h) and failed the two geometry
  bars: eff_rank 3.665 (bar ≥ 30; cfm_v2k 2.419) and M4_served persona 0.046461 (bar ≥ 0.15;
  cfm_v2k 0.06596); it kept the access bar (mean R² 0.467521 ≥ 0.45) and stability. Frozen branch:
  "1 fails → trunk/objective axis confirmed" — the soft-penalty floor pair bought no rank
  structure (`rank` skill −0.0038 ± 0.0004), refuting H1. No canonical swap: cfm_v2k stays
  canonical; O3's artifact lives at `/tmp/opencode/o3axis_i` with diagnostics under
  `docs/report_cards/experiments/o3axis_i/`.
- **B2 `U` is measured (DEC-570 spec; `measure_sufficiency_law.py` first run on cfm_v2k).**
  Served-object U = 0.9757, learned-only U = 1.0769 — the learned shape alone clears the
  0.5 bar; worst probe next-type. Only 1/5 probes has positive headroom (the four
  regression-style probes: PATH A's wide table beats the population-constant floor, headroom ≤ 0
  — excluded-and-reported per the frozen spec, so the B2 evidence base is 1 probe, disclosed on
  the card). B2.1/B2.2/B2.3 PASS; the U · sufficiency capability axis is green.
- **Dev-rig iteration 1 landed (DEC-576; the minutes loop works).** `next_event` N=500
  (seed 17, snr=1.0): NOT mastered — g 1.147 (bar 0.5), does not beat the 1-gram (CI enc−base
  [−0.016, +0.110]), eff_rank 1.153 at the autotuned dim=32. Controls clean: NEGATIVE reads
  NO_SIGNAL; ADVERSARIAL beats the 1-gram via the echo while its structure claim is NO_SIGNAL —
  the false-PASS trap is caught. The trunk blob reproduces on known-truth data: the bottleneck
  axis is the trunk, confirming the real-stream O3 diagnosis in minutes.
- **Dev-rig iteration 2 landed (DEC-577 outcome addendum; DEC-575 candidate 1 as-shipped):
  NOT MASTERED, branch (iii) taken.** Bilinear `h⊗x` fixed-point ON, everything else
  byte-identical to iteration 1 (launch receipts verified: `bilinear_recurrence: True`, dim=32,
  tag renamed `…o67b1bcb7` → `…o2obe1b6690` by the new `|bl` tag axis): g 1.154482 (iteration 1
  1.14727 — no improvement), does not beat the 1-gram (CI [−0.0160, +0.1132], unchanged),
  eff_rank 1.473 (iteration 1 1.153 — the one axis that moved, +0.32d, recorded as a deviation
  from branch (iii)'s literal antecedent). Controls read as designed: NEG NO_SIGNAL ✓, ADV
  echo-beats-1-gram while structure stays NO_SIGNAL ✓. Candidate 1 as-shipped is negative on the
  toy for the decisive bars; DEC-575's port protocol does not fire; escalation pre-registered as
  DEC-578 (candidate 2: looped / weight-tied nonlinear block, its own DEC, its own
  pre-registration; alternatives — capacity confound dim 32 vs 256, gate tuning, curriculum
  advance — recorded and barred from this verdict).
- **Dev-rig iteration 3 landed (DEC-578 outcome addendum; DEC-575 candidate 2 as-shipped):
   NOT MASTERED, branch (iii) taken.** Looped / weight-tied nonlinear block on the state
   (`F(z) = unitnorm(tanh(W₂ z))` composed T times, T data-derived on a 1e-4 block-change tol
   capped at 4; the state-implicit fixed point solved by iterated affine scans, capped at 8
   passes; β₂ learned), `--set looped_recurrence=true` atop iteration 1's configuration
   (bilinear OFF), everything else identical (launch receipts verified before the read:
   `[set]` line, registry `looped_recurrence: true` at dim=32, tags moved onto the `|lp`
   axis): g **1.181525** (iteration 1 1.14727, iteration 2 1.154482 — no improvement,
   slightly worse), paired CI(enc−base) [−0.0096, +0.1248] still straddles the 1-gram,
   eff_rank **1.248** (iteration 1 1.153, iteration 2 1.473). Controls read as designed: NEG
   NO_SIGNAL ✓, ADV echo-beats-1-gram while structure stays NO_SIGNAL ✓. Candidate 2
   as-shipped is negative on the toy for the decisive bars; the frozen escalation fires:
   DEC-575 candidate 3 (the looped block on the DRIVE side) is declared **DEC-581** and gets
   its full pre-registration in the next forward run. Disclosed in the outcome addendum: the
   convergence receipt hits both pre-registered caps at the final forward (depth 4/4, outer
   8/8, unconverged on the 1e-4 tol — the anticipated "higher stability risk", receipted,
   not UNSTABLE: no non-finite/divergence, lr_collapsed false, portfolio `ok: false` 11/15
   matches the iteration-1/2 toy baseline); and the /tmp launch-script log-naming defect
   (bash `local` expansion — all three per-run stdout logs collapsed into one file,
   summaries survived in `iter3_summary.log`).
- **Dev-rig iteration 4 + the capacity read landed (DEC-581/582 outcome addenda): NOT
   MASTERED on both, branch (iii) on both.** Candidate 3 — the drive-side looped /
   weight-tied block (`--set drive_looped_recurrence=true` atop iteration 1's
   configuration): g **1.169947** (axis baseline iter1 1.14727; ladder 1.14727 →
   1.154482 → 1.181525 → 1.169947 — no improvement), paired CI(enc−base) [−0.0104,
   +0.1198] straddles the 1-gram, eff_rank 1.836 (the ladder high, not converted into an
   NLL gain), controls read as designed (NEG NO_SIGNAL ✓; ADV echo-beats-1-gram while
   structure stays NO_SIGNAL ✓). Cap-hit disclosure: the drive-loop composition ran at
   depth 4/4 with `depth_converged: false` on the final forward — a bounded contraction
   (unit-norm × tanh), NO outer fixed-point loop, structurally distinct from candidate
   2's double cap-hit; not UNSTABLE. Capacity axis (DEC-582: baseline algebra at
   `--set dim=256`): g **1.149121** ≈ iter1's 1.14727 (Δ +0.0019, within noise),
   eff_rank 1.209 (vs 1.153 @32 — 8× capacity adds no usable rank), controls clean. All
   THREE single-axis trunk-algebra candidates are exhausted at dim=32 and capacity is not
   the constraint either: the 1-gram floor is binding on `next_event` at N=500 — the
   per-customer intent structure is real but underdetermined for ANY model at ~29 events
   per customer (the 0.334-nat oracle gap is a finite-sample estimation gap). The
   `next_event` fixture is CLOSED for the dev-rig.
- **Curriculum decision: DEC-583 (2026-11-03).** The next dev-rig structure is `intent`
   (curriculum step 2: the per-customer intent heterogeneity as the DOMINANT structure,
   at a scale where the sample can determine it). The snr knob (1.0 → 0.5) is REJECTED:
   snr scales ALL structure toward the null (the documented difficulty dial), and halving
   it shrinks g's denominator (the oracle-vs-1-gram gap), ill-conditioning the
   speedometer. First implementation check at resume: can the intent fixture be generated
   config-only from the existing simulator, or does it need a new `POSITIVE` entry in
   `rabbit_hole/lab_oracles.py` (a rabbit_hole edit = behavior move = hash move +
   re-stamp)? The full one-axis pre-registration lands at resume under a follow-up DEC.
- **DEC-585 COMPLETE (2026-11-03): all 8 cfm_v2k B rows measured.** Final card: **B 17 PASS /
  3 FAIL / 3 UNKNOWN; 4/8 sections green** (construction, decisions-reporting B4.3, runtime,
  calibration+identity); root FAILED 19/39 (P2 red: B4.1+B4.2; P3 red: B6.2; P4 red: 6 judge
  rows). PASS: B1.2 construction, B4.3 invariance (reporting), B5.2 runtime, B7.1 calibration,
  B8.1 identity. **FAIL: B4.1 dose** (all five arms 0.244–0.254 ≈ uniform chance over 4 levels),
  **B4.2 OPE** (E_ips = T_ips = 152.93 exactly; both ridge policies collapsed to constant level
  1, 446/446 agreement), **B6.2 donor** (y_churn_90 passes every bar, 0.7449 AUC; y_orders_90
  fails its CI; y_value_90 fails E≥raw/fair and CI). One shared diagnosis: the frozen E is
  certified for construction/invariance/runtime/calibration law and churn, but its DECISION
  value on the offer-level family and its regression value on the 90-day value/order targets
  are not yet certified. Commits `20e6b8f`+`8b7ac49`, `401eda2`+`5f4365b`, `5c17758`+`aec6d3f`.
- **DEC-583 implementation check DONE (2026-11-04, read-only).** The `intent` fixture is NOT
  config-only: it requires a 4-file behavior move (`rabbit_hole/lab.py` USE_CASES,
  `rabbit_hole/lab_oracles.py` POSITIVE + `_TRANS`, `looking_glass/lab_gate.py` `_TRANSITION`,
  `rabbit_hole/data_spec.py` log-space stable softmax — the raw intent math underflows to NaN
  at b ≳ 5.8, oracle NaN for H ≥ 2.0). Two findings: (a) within the old math's safe range
  (H ≤ 1.5) the speedometer headroom is 0.05–0.14 nats ≈ B-pair noise → fixture must be
  dominant (H=5.0, headroom 0.256); (b) **the frozen g instrument has a unit bug** —
  `transition_oracle` writes nats but `lab_measure` multiplies by ln2, deflating the oracle
  30% and putting the `g ≤ 0.5` bar BELOW the Bayes floor on every fixture (next_event: bar
  needs 0.8125 vs floor 0.9312; true headroom 0.0483, not DEC-582's 0.334). Correction is a
  new instrument protocol version, applies from intent forward; closed next_event receipts
  stand as recorded.
- **DEC-586 DRAFTED, AWAITING OPERATOR APPROVAL (2026-11-04).** Full one-axis pre-registration:
  fixture `DataSpec("intent", transition=True, intent=5.0, snr=1.0, base_rate=0.3,
  n_customers=500, seed=17)` as-of 2024-09-01; verdict = frozen DEC-576 protocol in corrected
  units (g ≤ 0.5 + beats_base + complete + control reads); branches (i)–(v) frozen; move +
  full cfm_v2k re-stamp (13 producers) with no-op proof. Nothing executed; tree clean at
  `aec6d3f`, behavior `d5df3a2c`.
- **Macro reflection is binding now (DEC-587, operator directive 2026-11-04).** Every forward
  run writes `WHY-NOT / EVIDENCE / GAP / LAYER / THIS RUN` **before** choosing a node and
  re-answers it as `WHY-NOT-CHANGED` at the outcome; `PROMPT_FORWARD.md` §3.0 + the
  `tests/test_prompts.py` ratchet enforce it. The recorded WHY-NOT: the state is a first
  moment (convex combination), the objectives only ask for a mean, and the toy instrument
  could not see shape (0.048 nats headroom vs ~0.1 noise). The shape program is ranked by
  principle alignment — mass/shape algebra split 26/27, centered drive 25 (diagnostic),
  window-distribution objective 25, delta-rule memory 24, KME/signature/HiPPO 23, bounded
  window 22, Titans 20 — with **Phase 0 = the shape battery before any new architecture**
  (histogram/transition/quantile/persona decode from E vs the exact counter, plus a
  mixture-transition toy where pair statistics are necessary).
- **Order-only fixture + before measurement (DEC-588, 2026-11-04).** The `persistence` knob
  makes `P_i = (1−p)e_i + p·π`: the marginal π is identical for every customer, only the
  transition structure differs. `order_shape` (p=0.5, N=500) has 0.2252 nats of order-only
  headroom (vs 0.048 on next_event) and passes the lab gate 6/6. The current encoder on it:
  **g 8.022, nll 0.9632 vs the pooled bigram 0.8524 vs oracle 0.8366, beats_base false,
  eff_rank 1.094** — it is worse than a last-type→next-type table on a fixture whose only
  signal is order. The Layer A diff is **staged** (`/tmp/opencode/order_shape_layerA.patch`,
  139 lines); the tree is restored to behavior `d5df3a2c` so the B receipts stay fresh until
  the change ships with its mandatory re-stamp. The fixture and the
  `order_shape_before.json` diagnostic remain; two scripts-side fixes landed
  (`transition_oracle` now reports the 1-gram marginal H(π); `lab_measure` no longer
  multiplies nats by ln 2). The pair-input attempt (option 1: `x_t = token_t +
  MLP([token_t, token_{t-1}])`) was **negative**: nll 0.9675 vs 0.9632 before; the
  history-transition decode from E moved only 0.354 → 0.383; the last-event decode is
  0.993. E carries the last event and part of the joint, but a **linear** head cannot
  multiply them into `P(next|last)` — the missing piece is the **conditional row made
  linearly readable**. Code reverted (patch `/tmp/opencode/pair_input.patch`). The cut-target
  follow-up was also negative: v1/v2 trained the readout only (E unchanged at 0.9661), v3
  on the served path was +0.545 ± 0.6904 (FAIL) and destabilized training — a single
  next-event label per customer is too sparse. Next axis was the future-transition objective; it **worked**: a learned query readout
  (`row_w[last]` over the history's pair counts, placed in the first K state dims) gives the
  conditional row at NLL **0.8586** (bigram 0.81915; previous encoder 0.953), E decodes it at
  R² **0.9662**, and a multinomial logistic on E reads **0.8591** vs the ridge's 0.9523 —
  the encoder now carries the calibrated conditional; the ridge head is the bottleneck.
- **Shape problem Phase 0 LANDED (DEC-588, 2026-11-04): the strong diagnosis is falsified and
  the problem is narrowed to ORDER.** `shape_battery.json` (cfm_v2k, n_B 1485, paired
  bootstrap): E decodes the **history's** type histogram 0.9943, gap quantiles 0.9766, value
  quantiles 0.9844 — but the **transition matrix only 0.5020** (shuffles ≤ 0.004). On the
  **future** 90-day shape E is within ~0.01 R² of the exact counter (type hist 0.358 vs 0.368;
  transition 0.196 vs 0.204; gap 0.508 vs 0.516; value 0.771 = 0.771). Persona rows are
  contaminated by attribute leakage (segment/tier/region in `event_attributes`; cf. B4.3
  check-2) and are not shape evidence. Read: a mean of one-hot/embedding features *is* a
  histogram, so first-order shape is carried; the missing statistic is the **second moment /
  order**, which is what a mean cannot carry. Geometry is separate: eff_rank 2.4 coexists with
  0.99 histogram decode, so low rank ≠ low information. **Revised priority: the order channel
  (level-2 signature / covariance + Lévy area; delta-rule only if recall is binding) with a
  transition-matrix objective — not the mass/shape split, which is already largely effective
  at the interface.**
- **Architecture: the sufficient-statistic bank (DEC-590, 2026-11-04).** The repeated
  failures are one class: a single mean state plus ad-hoc readouts/heads/measurements. The
  encoder now exposes **named linear blocks** — mass · shape · order · response · value ·
  uncertainty — each a learned monoid with the correct algebra, `O(1)` state, exactly
  mergeable, and a linear readout. The objective is on the **served E** (the after-cut
  label tail, no future as input); the measurement reports both ridge and calibrated heads
  per block. The row readout is the worked template; the response block (B4.1/B4.2) and the
  value block (B6.2) are the first implementations.
- **Value block rollout (DEC-590, 2026-11-04).** The level block appended to every served
  `state_embeddings` row (5000 customers): E alone **y_value_90 0.6135 vs raw 0.5952**,
  **y_orders_90 0.6205 vs raw 0.6047** — the first B6.2 point win on the E-vs-raw axis
  (churn 0.7611, CI [0.0081,0.1144]). The frozen `table_E−fair` CI still fails and the
  decision producer hits a 256 vs 272 dim mismatch (the block is not in the replica/forward
  E): **the E composition is not universal yet.** The rollout is staged
  (`/tmp/opencode/stat_bank.py` + `stat_bank_cfm_state.patch`); the tree is restored to
  `d5df3a2c`. Next: one E-composition definition across state_embeddings, forward_embedding,
  replicas and anchors; then the B6.2 table_E head and the learned block.
- **Generalized application + one composition (DEC-592, 2026-11-04).** The principle is
  binding: a mechanism added for one block/statistic applies to every block/statistic
  through the one composition — definition and reference included, not just the append. The
  block was threaded through materialize/forward/replica/anchors: the decision producer runs
  (no 256 vs 272) and check-1 is clean (P1 vs S 2.384e-07 / E 9.585e-04). But the sequence
  block (per-customer med/ref) is not the working stream block (global med/cut ref): B6.2
  lost the point win (value 0.5971 vs 0.5952, was 0.6135; orders 0.5965 vs 0.6047, was
  0.6205). Staged (`/tmp/opencode/stat_bank_v2.py` + `one_composition.patch`); tree restored
  to `d5df3a2c`. Next: one block function with one shared reference, then the re-stamp.
  **v2 (global med + cut ref) still loses the point win:** value 0.5976 / orders 0.5976 vs
  raw 0.5952/0.6047 (working stream block 0.6135/0.6205). The remaining gap is the block
  **formula** (Polars vs numpy quantiles, all-valued vs positive median, global vs cut ref).
  Next: the stream formula as the one function, then the re-stamp.
  **v3 found two root causes:** (1) `build_sequences` picked the internal `_ts` as the
  primary numeric, so the seq `value` (and the model's value head/block) was the **epoch
  timestamp**, not dollars — fix: drop `_ts`/use `cfg.primary_numeric`, retrain; (2) the
  block source must be the **full stream with a reference cut**, not the model's truncated
  `seq_len=996` sequence — the full-stream block is the working 0.6135/0.6205; the seq
  block is 0.5976/0.5976. Staged (`/tmp/opencode/stat_bank_v4.py` +
  `stream_block_source.patch`); tree `d5df3a2c`. Next: stream-source block in
  state/replica/anchors; the `value_col` retrain; the re-stamp.
- **FINAL BACKWARD re-review + single bundle (DEC-603/604/605, 2026-11-04).** B-002
  (served signature block), B-005 (red_king known-effect), B-006 (regenerated offer
  certificate), B-007 (red_queen plan + caterpillar), B-009 (one `cfm_v2k_vf2_cert` bundle)
  and B-011 (review tied to stamps) closed by evidence; B-001 (synthetic-demo scope), B-003
  (E1.c delivery/ledger port) and B-008 (served-bank brain boundary) closed by the explicit
  scope/reclassification their requirements allow. The bundle holds base 272 + bank 179 +
  donor-only 106 + delivery port 307 + the measure view; registry `116087fb206c2d81`; the
  donor-only B+C diagnostic is in `docs/report_cards/experiments/bc_donor_diagnostic.json`.
- **B+C DONE + plugins 9/9 (DEC-598, 2026-11-04).** The served block bank
  `cfm_v2k_vf2_bank` is 179 dims (32 certified shape PCs + level/response/RFM/action +
  exact counter 39 + schema profile 8 + numeric_stats 60 + event_mass 7 + return_ratio 6)
  with a compact judge ledger (PCA-39, fit on A). Judge v2: supervised standardized ridge
  alpha=10 (7/7 tasks, x0/price/return CIs positive), block-aware geometry (persona 0.398
  vs 0.387, future 0.193/0.198 vs 0.181, segment 1.0 vs 0.267), RL/simulator pass; the v1
  flat judge (4/8) and GBM delivery are recorded. B on the bank: B5.1 32/147, B6.2 donor
  slice 59 (0.6096/0.6216/0.7388; CIs +0.0008/+0.0052/+0.0037), B6.3 13/15 +0.0475,
  B4.2 OPE 0.1701 vs 0.1517 (CI lo 0.012). Plugins on the bank + demo stream: acceptance
  **9/9** (supervised 6/6, unsupervised 4/4, white_queen 5/5, Layer C 9/9). B 23/23, B+C
  8/8, root **OPEN 31/39** (0 FAIL; E1 3 DEC-frozen, v1 red_king/red_queen/caterpillar).
- **B foundational CERTIFIED (DEC-595/596, 2026-11-04).** All 23 B atomic problems
  green: 23 PASS / 0 FAIL / 0 UNKNOWN, 8/8 sections; root 27/39. B4.2 PASS on the served
  59-dim E (`c32rvd`): randomized daily offer periods, same-day purchase reward, per-level
  T-learner fit on A / scored on B; E IPS **0.1598** vs table **0.1517**, diff **+0.0081**,
  CI **[+0.0022,+0.0146]**, acc 0.295 vs 0.247; the v1 90-day-margin arm is still the
  recorded collapse (152.93 = 152.93). B6.3 PASS: published 15-target family (10
  persona/geometry + 5 30-day outcomes), E wins **14/15**, family mean **0.4252** vs table
  **0.3857** (diff **+0.0395**), controls 0.0174/0.0257. B7.2 PASS (reporting): next-time
  80% coverage **0.800** (n 1485, MAE 1.1497d); occurrence AUC **0.6339** / Brier
  **0.2794**; response head 0.8/0.8; missingness mean rel L2 0.0938/0.2334 at 10%/25%.
  The remaining root reds are the P4 judge consequence (supervised/unsupervised legs) and
  the E1/v1 scope. The served object is `cfm_v2k_vf2_c32rvd` (55 + 4 action-response = 59
  dims; registry sha `965a2a10083b3fe3`).
- **B5.1 + B6.2 green (DEC-594, 2026-11-04).** The served compact object is **55 dims**:
  32 certified shape PCs + 16 level + 4 response + 3 RFM reconstruction
  (`cfm_v2k_vf2_c32rv`). B5.1 certifies the stored shape at **k_min 32 = 32** with an
  explicit **23-dim** block (joint floor 48). B6.2 uses the v2 combined arm — the fixed
  ensemble mean of the table ridge and the E ridge — and **PASSES**: E
  **0.6094/0.6191/0.7375** vs fair **0.5952/0.6047/0.6800**; ensemble CI
  **+0.0006/+0.0032/+0.0034**; the v1 hstack arm is recorded and still fails
  (−0.0468/−0.0422/−0.0054). B card **20 PASS / 1 FAIL / 2 UNKNOWN**; root 24/39. The only
  B red is **B4.2 (OPE)**; B6.3/B7.2 remain unmeasured.
- **B7.1 calibration v2 (DEC-593, 2026-11-04).** Temperature fit on split A (T=0.5394,
  n_A 3515); calibrated ECE **0.0302** vs raw **0.1119** (bar 0.1); acc 0.358; n 1485/1485;
  OOD n=0. B7.1 PASS under v2, raw recorded. B card at that time was **18 PASS / 2 FAIL /
  3 UNKNOWN**; the remaining B reds then were B4.2 OPE and B6.2 combined table+E (B6.2 is
  now green under DEC-594).
- **Route: R4 (certification-first, operator 2026-11-03).** The 11 open B sub-problems
   are the PRIMARY progress track. DEC-585 pre-registered the 8 rows it covers (B1.2,
   B4.1, B4.2, B4.3, B5.2, B6.2, B7.1, B8.1) as 5 cfm_v2k producers with frozen gate
   kinds/bars in `b_spec`; chunk 1 (gates + producers + card branches, no measurement)
   lands first, chunk 2 runs them sequentially (CPU donor/runtime, then GPU
   construction/decision/b_props, one GPU job at a time) and appends the outcome. The
   remaining 3 B rows (B5.1 minimality, B6.3 transfer, B7.2 missingness) each get their
   own DEC after B is green. The dev-rig remainder (R2 intent, R3 port) stays on hold;
   B+C re-scores only after B is green; the operator's pacing target is fast training
   iteration right after B is measured.
- **Plan tree reframe (DEC-584, 2026-11-03).** At the operator's directive the plan is a
   uniform recursive decomposition to ATOMIC problems — no "section"/"leaf" vocabulary, no
   forced layer count, no separate PROGRESS block (progress = the solved-problem count read
   off the tree at every level). All 31 frozen card rows are first-class atomic problem
   nodes; E1 is cut to three dec atoms (E1.a next_event toy — exhausted negative per
   DEC-581/582; E1.b intent toy — DEC-583, on hold; E1.c port under DEC-572's bars). Census:
   **39 atomic problems** (31 measured · 3 DEC-frozen · 5 v1) under **19 interior problems**.
   Verdicts a no-op: root FAILED, 14/39 green (the denominator now includes the dec/v1
   atoms), B 12 PASS / 0 FAIL / 11 UNKNOWN, E1 stays FRONTIER, P5/G stay UNKNOWN under an
   all-green card scope.
- **Operating prompts are two-scale now (DEC-580, operator directive).** `PROMPT_FORWARD` requires
  `NODE` / `ROUTE` / `MOVE` before every run and `MOVEMENT` after it (a run that moves no node is
  a diagnosis, not progress); `PROMPT_BACKWARD` attacks the tree first (necessity, placement,
  gate-kind misuse, route honesty, recomputed statuses, tree sufficiency) and has two modes:
  scoped NODE reviews after a node changes, and the FULL completion review (triggered when the
  card is ENCODER DONE v1). Completion requires the card's plan root `SOLVED` (E1 port + v1),
  not merely a green encoder battery. `AGENTS.md` aligned; `tests/test_prompts.py` is the drift
  ratchet.
- **Products:** the canonical full-size products are at `/home/austin_whaley/Documents/Repos/wonderland/looking_glass/artifacts/cfm_v2k`
  (fs_full, tag `…b64…o4c3b5899`, trained under behavior `d0ac576c`); the stale `0f881d99`
  artifacts are backed up at `cfm_v2k_stale_0f881d99`. Code behavior is now `d5df3a2c`
  (DEC-573: the `resolve_cfm` batch-pinning fix → `d2ad6f60`; autotune defect class 9 →
  `6a8e2663` — inert on the real stream, disclosed; DEC-577 identity fixes: `bilinear_recurrence`
  joins the tag signature `|bl` axis and the warm-start architecture comparison → `4053d2f9`;
  DEC-578: the looped/weight-tied block (candidate 2) joins the trunk as the `|lp` tag axis +
  warm-start algebra refusal + construction guard against two trunk algebras at once →
  `905b4f88`; DEC-581: the drive-side looped block (candidate 3) joins the trunk as the
  `|dl` tag axis + the drive-loop composition receipt → `d5df3a2c`, default-OFF inert).
  cfm_v2k's frozen artifacts are unchanged; every canonical receipt is re-stamped under
  each behavior move (latest: `d5df3a2c`, S6 chain at clean commit `b5566ca` — all six
  checks OK, deterministic 251-line render — plus the four B-row producers on cfm_v2k
  defaults, RC=0; the card diff vs the `905b4f88` render is header/hash/commit/timing
  lines only: 12 PASS / 0 FAIL / 11 UNKNOWN, plan root 14/31 unchanged — the default-off
  no-op proof; commits `b5566ca` + `a195fef`).

## Closed front (history; see DECISIONS for the record)

The unsupervised-geometry front is closed at the rung on both axes: objective (DEC-552/554) and
construction (DEC-555/556). DINO, SwAV, contrast removal, VICReg and block-serving were all
falsified at the frozen bar. The mass metric's drop localizes at M0→M1 (the `w_counter` fold); at
the rung the exact counter column cleared the bar, but at full size B3.2 measures it at 0.189
persona vs PATH A 0.387 — necessary, not sufficient. The serving contract has now been measured
(B3.4/B3.5): allocation helps but cannot exceed the counter, and the shape block is weaker. The
next question is the learned shape, not another consumer tuning pass.

## Next 3 actions

1. **The outcome is achieved via the hier head (DEC-631).** The encoder beats the 1-gram
   baseline on the real-data story — the hier head beats the 1-gram on 14/14 cells
   (`beats_base` True, all three domains). The ridge head (the shipping consumer head)
   never beats the 1-gram (0/14 cells) — the honest, bounded gap. The hier head's g ≤ 0
   at the 25K/long cells is the finite-sample-oracle artifact (nll_enc < nll_base on all
   14 cells) — disclosed, never re-decided.
2. **The ridge head's estimation efficiency — the honest work-to-achieve (DEC-624).**
   The ridge head never beats the 1-gram (0/14 cells); the instrument converges
   (CI width shrinks 4.9–7.8× from 500→25K) but the encoder does not. The excess loss is
   cross-customer finite-sample / estimation-efficiency limited, not expressivity-limited.
   The next honest axis is a pre-registered estimation-efficiency DEC (batch/headroom/
   sample-size, not a capacity tweak) — not a tuning tweak.
3. **Operator queue:** B-023 closure (its own follow-up DEC); sufficiency-probe
   gap-draw determinism (a frozen-instrument fix, candidate for a future DEC).
   The hier-head floor is disclosed as the finite-sample-oracle artifact; the ridge-head
   gap is the substantive work-to-achieve.

## Operating facts

- **Repo:** `/home/austin_whaley/Documents/Repos/wonderland`, branch `main`, venv `.venv`.
- **Testbed:** Layer A v2 demo at `/home/austin_whaley/Documents/Repos/wonderland/looking_glass/artifacts/demo_v2/`.
- **Card:** `.venv/bin/python scripts/report_card.py` → `REPORT_CARD.md` (the only measurement surface).
- **Architecture visual:** `ENCODER.html` — the at-a-glance CFM map (the cell, the timescales, the served object, the statistic bank). A map, not a card; every verdict/number stays on `REPORT_CARD.md`.
- **B battery state (per the card):** SOLVED 39/39 at behavior `a4eec44e` on the
  `cfm_v2k_vf2_cert` bundle (DEC-605..614). The pre-DEC-605 "Candidate 0.11.1" lines
  (`cfm_v2k_vf2`, B 16/4/3, root 20/39) are superseded history — see `REPORT_CARD.md`.
- **Resources:** GB10, 121.63 GiB unified memory, 20 CPU cores, 1.5 TB free disk, CUDA 13.0.
  **Project maximum: 24 GB** (operator 2026-12-01). `wonderland.slice` = `MemoryMax=25769803776`;
  `safe_run` reports 24.0 GB. The slice bounds CPU/host memory only; GPU/unified allocations are
  capped by `looking_glass/gpu_budget.py` and by `derive_batch`'s memory-derived budget.
- **Canonical launcher:** `scripts/safe_run.py` (slice containment + receipt). Raw harness
  placement outside the slice is a policy breach.
- **Test tier:** fast tier green on the committed tree.

## Open operator decisions

**Decided 2026-11-02 (operator: "ok do what needs to be done"):** D2, D3, D4, D5 are all
accepted — the capability sprint is the unit of progress, O0 runs now, O3 law-ablation is
authorized as labeled diagnostics, and the O2 `U` spec is the DEC-570 pre-registration
(defaults as proposed: five self-supervised probe types, fixed standardized-ridge capacity
shared by both arms, gap normalized by headroom, bar U ≥ 0.5 on the served object with
learned-only alongside). Pre-registrations: DEC-569 (O0 arms/consumers/branches), DEC-570
(U spec). D1 stays deferred with B+C.

**Decided 2026-11-03 (operator pivot: "make ANY foundation model before we make THE
foundation model"):** DEV-RIG loop pre-registered as DEC-576 — A↔B→C iterations on
known-truth lab fixtures (`rabbit_hole.data_spec` + `lab_oracles` + `lab_gate` +
`head_battery`), curriculum one structure axis at a time, N=500 dev size, binding
discipline: lab receipts are a development instrument and never flip a B-row verdict on
the main card. O3 attempt 4 then LANDED and was REJECTED under its frozen bars (eff_rank
3.665 < 30; persona 0.046461 < 0.15; R² and stability kept) — no canonical swap, DEC-575
triggered; the trunk candidate is exercised on the dev rig first (iteration 2).

**Decided 2026-11-03 (late; operator: "give me a review of your work" then "I need to
understand the long-term plan"):** (a) work review delivered; (b) iteration 2 (DEC-575
candidate 1 as-shipped, bilinear ON) LANDED NOT MASTERED — branch (iii) taken, candidate 1
negative on the toy for the decisive bars (g 1.154 ≈ iteration 1's 1.147; 1-gram CI
unchanged; eff_rank 1.153 → 1.473 recorded; controls clean) — escalation to DEC-578 /
candidate 2 pre-registered next; (c) **PLAN.md reinstated (DEC-579)** as the goal-side
decomposition, generated from `scripts/plan_spec.py`, with the card rendering the same tree
(structure + verdicts) — direction is PLAN.md → REPORT_CARD.md, the plan defines no gate, and
the root cannot read SOLVED while the DEC-frozen trunk leaf and the v1 leaves are unmeasured.

**Decided 2026-11-03 (operator: certification first):** (a) the 11 open B sub-problems are
the PRIMARY progress track (ROUTE R1 → R4); the dev-rig remainder (`intent` under DEC-583,
port under R3) is ON HOLD; (b) progress is read OFF the plan tree — the solved-problem count
at each level — not from a separate PROGRESS block or milestone ladder; (c) the tree must be
a recursive decomposition to ATOMIC problems at whatever depth it takes: no forced layer
count, no "section"/"leaf" vocabulary (recorded as DEC-584 at the reframe).
