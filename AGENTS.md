# AGENTS.md — Working Principles for `wonderland/`

This file governs every change to the system. **Start at `docs/INDEX.md`** for orientation —
the repository map (code, evidence, canonical commands, vocabulary). It is a **doctrine**, not a
checklist of values. Where an example implies a constant or a procedure, treat
it as an *intent* and implement the mechanism that achieves it **adaptively**.

The system (one-way): `rabbit_hole → looking_glass → plugins → red_king → red_queen`,
with `white_queen` (OPE certification) and `caterpillar` (read-only interpretability)
hanging off `plugins`.

## The project — a universal foundation model for event streams

**Input an event stream → encode it → produce a foundation model that emits UNIVERSAL
FOUNDATIONAL EMBEDDINGS — and that does BETTER THAN THE EXISTING METHODS.** That is the
current focus. Concretely: one pretrained, self-supervised, domain-agnostic encoder whose
FROZEN output is the "universal donor" that everything downstream builds on — and whose
FROZEN output beats the existing methods (the 1-gram baseline) on the real-data story,
so that it is a foundation, not a green receipt.

**Scope (binding): the customer event stream only, until it is mastered.** We are running
the customer event stream (`demo_v2`, the certified prototype) and NOTHING ELSE. The
clickstream (`clickstream_sessions`) and sensor (`sensor_fleet`) streams are NOT being
worked on yet — they are not the scope of this loop. The real-data story's per-domain
receipts (sensor_fleet, clickstream_sessions, server_logs) are the dev-instrument
measurements recorded for the real-data story, not the work-in-flight scope. The customer
event stream is the focus until it is mastered; clickstream and sensors are deferred until
the customer event stream is mastered.

Work in **two layers — do not conflate them**:

- **Layer 0 — the universal foundation embedding (NOW).** **One stream in → one foundation model
  out:** for any given event stream, one encoder (trained on *that* stream) maps its events to
  per-customer, per-time vectors, **universal** in the sense the pipeline adapts to any schema:
  - **self-supervised** (no labels in its training),
  - **reusable / frozen** (downstream reads it; never mutates it),
  - **schema- and domain-agnostic** (the *pipeline* handles any schema, no code changes; a model
    is trained **per stream** and never cross-applied),
  - **transferable** (many downstream tasks — including held-out/unseen ones — get signal
    from it above raw features),
  - **shared geometry** (similar customers land near each other — a general space).
- **Layer 1 — certification (NEXT).** Quality guarantees layered on top of a universal
  embedding: *sufficiency* (nothing that matters is lost), *minimality* (smallest such
  object), *decision-sufficiency* (counterfactual/action sufficiency), measured by `U`
  below. These are upgrades to **certify**, not part of the definition of a foundation model.

The aspiration the certification layer measures (Layer 1, precise):

> `embedding(customer, t)` = a **minimal, bounded, universal sufficient statistic** of the
> event stream — the smallest fixed-size object that loses nothing about the future, for
> prediction AND decisions, such that **any present or future consumer — ours or another
> team's, known or unknown — is covered BY CONSTRUCTION**, not by enumeration. It must be
> **predictive** (supervised), **structure-revealing** (unsupervised, usable geometry), and
> **decision-sufficient for the declared action/reward family** (RL loses nothing): a perfect
> distillation, not a lossy summary, *including magnitude/level* (which summaries like RFM
> keep and a contractive state must not lose).

**The certification metric** (`U`): `U = 1 − worst-case_{τ} oracle-gap_τ`, where oracle-gap is
the EXCESS loss (beyond the Bayes floor) of predicting the future from `E` vs from the **full
history**, over a **broad, adversarial, held-out, self-supervised** family, at **fixed
capacity**. `U → 1` ⟺ sufficient. Never judged against our known tasks. See
`docs/SPINE.md` Appendix A.

**Anti-overfit clause (binding).** To stay universal and not drift into designing for our known
use cases:
- Layer B is **self-supervised only**; no downstream labels/tasks in its training.
- The **reference is the full-history oracle** (Bayes floor), never a hand-chosen feature set or
  our task list.
- The task family stays **broader than any consumer** and is **adversarially grown** to expose
  blind spots; universality is a **worst-case (minimax)** property, reported at fixed capacity.
- **Known use cases may VETO (gates), never SHAPE the encoder.**
- Sufficiency guarantees information is *present*; **accessibility** (simple probes / usable
  distances) and **geometry** (isotropy/rank) are separate, gated requirements.
- Coverage is over **functions of the observed stream**; unlogged events/confounders are carried
  as **uncertainty**, never faked.

---

## Top-level principles (the operator's charter)

These are the project's **top-level principles** — deliberately **broad strokes**. **Every
decision must align to them**; a change that violates one is wrong regardless of any metric it
improves. The detailed engineering doctrine below ("Principles" 1–16) **elaborates** these — it
must not contradict them.

1. **Universal** — **one *architecture* for any event stream**: schema-agnostic, resolves its own
   configuration from whatever it sees. **A model is trained *per stream* and is NEVER applied to a
   stream it did not train on** — "1 stream in → 1 foundation model out." Universality is a property
   of the *pipeline*, not of shared weights across streams. (subsumes *adaptability-of-architecture*,
   *scale-invariance*.)
   **Generalized application (binding, DEC-592).** A mechanism added for one statistic, block or
   quantity must be applied to **every** statistic/block/quantity it can serve, through the **one
   composition**. No single-block special case, no per-path block: if the level block is served,
   every served `E` carries it; if the order readout is trained, every path uses it. A mechanism
   that exists in one path and not the others is a **bug**, not a feature. "Well-rounded" means
   the block contract is universal, not that one row was patched.
2. **Adaptive & Dynamic** — everything resolves or learns from the input; behavior lives in
   learned state / config, never in source; input-conditioned dynamics. (subsumes
   *adaptability*, *dynamism*, *self-supervision*.)
3. **Lawful** — built on universal laws and symmetries: **compositionality** (the state is a
   mergeable homomorphism over event sequences), **equivariance** (time-translation, entity-
   and field-permutation symmetry), and the **correct algebra per quantity** (additive for
   extensive mass, bounded/contractive for shape, idempotent for presence if ever needed).
   (subsumes *invariants by construction*. Laws and symmetries outrank convenience.)
4. **Efficient** — linear-time, constant-state, incremental, minimal capacity; a capability
   that is correct but unacceptably slow, or needlessly large, is **not done**. (subsumes
   *speed*, *incrementality*, *minimality*, *cost-awareness*.)
5. **Robust** — fail safe and reject rather than clamp; **calibrated uncertainty first**;
   deterministic and stable from step 0; divergence / non-finite is a hard failure, never
   masked or rolled back. (subsumes *determinism*, *calibration*, *stability*.)
6. **Honest** — grounded in held-out / ground-truth signal and **falsifiable**; label-free
   upstream; never tuned to the metric it is judged by; never weaken a gate to pass. (subsumes
   *generality over fitting*, *self-supervision*, *falsifiability*.)
7. **Accessible** — information must be **recoverable by simple downstream consumers**, not
   merely present; a sufficient-but-entangled representation is a failure of this principle.
8. **Diagnosable** — the loop must **attribute a shortfall to a specific axis, propose the
   change that resolves it, and reason about how axes interact** (see below). Without this the
   design space is inert: it is how we turn "the embedding isn't good enough" into "axis X is
   the bottleneck, here is the fix, and here is what it costs axis Y."

**Conflict order:** Robust → Adaptive → Universal → Lawful → Efficient → Honest, with
**Adaptive and Robust outranking convenience, and Lawful (compositionality/equivariance)
second only to them**. Adaptive is second because the system must absorb new functionals by
construction, not by re-architecture (operator directive, DEC-591): a new requirement is a
first-class extension (a block/statistic/contract), never a one-off readout, head or
measurement.

### The loop ↔ axis contract (Diagnosable, in practice)

The design is decomposed into **axes** (input/tokenizer · dynamics · state · objective ·
training regime · interface; see the design-space notes). Each axis must be **independently
observable** so the loop can localize work:

- For every axis, keep an **axis scorecard**: a ground-truth metric + a *working / not* state +
  the current lever. A failing embedding must map to one (or more) axes.
- Attribute the bottleneck: run the cheapest experiment that **isolates one axis** on ground
  truth (matched control), and name the axis.
- Propose the **resolving solution** for that axis, cited to the principle it serves.
- Account for **coupling**: axes constrain each other, so a fix to one may cost another —
  e.g. tokenizer richness ↔ what the dynamics can express; linear-time dynamics ↔ expressivity;
  unbounded measure ↔ stability; objective ↔ what the state is pressured to hold; tokenizer
  universality ↔ objective task-freeness. Record both sides of every trade.

### Operating contract

The operator supplies principles; the agent aligns the solution to them. Every non-trivial
decision must cite the top-level principle(s) it serves, and `STATUS.md` / `DECISIONS.md`
record that alignment.

---

## The one rule

**Never encode an answer the system could learn or derive.**

A hardcoded constant is a decision that has been moved away from where the
information is. Push every decision to the place with the most information: the
data, the task, or a learner. If a literal must exist, it is a **fallback** —
resolved at runtime, recorded in a receipt, and overridable — never the source
of truth.

## Data layer

The canonical stream is **Apache Arrow** (`.arrow`/`.feather`, uncompressed IPC)
— memory-mapped and zero-copy into Polars/DuckDB. **DuckDB** is the query engine
over it; **Parquet** is for compressed archival. **No SQLite, no pandas — there
is no SQLite anywhere in this project** (the colony store migrated to native
DuckDB; looking_glass loaders read DuckDB; `white_queen/tribunal/ope` ingests
`.duckdb`/Parquet/CSV/JSON). Read via `rabbit_hole.stream.read_frame`; keep
consumers DataFrame-native (no row-wise dict materialization).

Style: **spaces** (4) everywhere — `ruff format` is authoritative; no tabs.

---

## Repository map & commands

Layers (one-way): `rabbit_hole` (data) → `looking_glass` (Layer B donor) → `plugins` →
`red_king` → `red_queen`, with `white_queen` (OPE certification) and `caterpillar`
(read-only interpretability) off `plugins`.

- **`looking_glass` = Layer B, the frozen customer-foundation donor.** One production
  stack: the `CFM` selective multi-scale SSM (`cfm_model.py`), trained self-supervised and
  frozen; plugins consume its `donor_embeddings` / `state_embeddings` tables read-only.
  There are **no factory functions and no alternate backends** (the old `create_*` /
  Mamba-2 `SequenceEngine` stack was deleted as dead code). Import submodules directly
  (`looking_glass.cfm_*`, `looking_glass.daily_states`, ...).
- **Run everything from the repo root** (`wonderland/`); the root `pyproject.toml` puts the
  package on `sys.path` (no install needed).
- Install deps: `python3 -m pip install -r requirements.txt`.
- Tests: `python3 -m pytest` (fast tier `-m "not slow"`); tests live in the repo-root `tests/`.
- Train + products: `python3 -m looking_glass.customer_foundation_model train --customers 25000
  --anchors 6 --as-of YYYY-MM-01 --db rabbit_hole/data/duckdb/customer_event_stream.parquet
  --out-dir looking_glass/artifacts/cfm`.
- Conventions: one responsibility per submodule, **no package-root re-exports** (import
  submodules); `scripts/` is not part of the package (it bootstraps the repo root onto `sys.path`).

---

## Principles

1. **No magic numbers.** Every threshold, budget, rate, dimension, window,
   weight, or cap is (a) inferred from the data (distributions, quantiles,
   measured statistics), (b) derived from problem size and resources, or
   (c) learned. A surviving literal is a documented conservative fallback.
   Smell: fixed step counts, fixed patience, fixed thresholds, hardcoded
   network widths, fixed clip caps.

2. **Train to convergence, not to a count.** "Perfectly trained" means *best
   held-out performance, stopping when improvement plateaus within measurement
   noise*, under a resource-aware budget derived from data size and hardware —
   never a fixed epoch/step count. Use governed training (adaptive schedules,
   numerical guards, early stop on a **grounded** metric). Never select weights
   by the same self-referential metric they optimize; validate on held-out or
   ground-truth signal.

3. **Make it learn; do not teach it.** Prefer learned behavior, representations,
   and weights over hand-specified rules — but only where supervision or labels
   actually exist. Supply structure and objectives; let the system discover
   thresholds, mixtures, and policies. If a heuristic is unavoidable, make it
   **calibratable from data** (empirical/conformal calibration), not a human
   guess.

4. **Adapt to the input by construction.** Every component resolves its own
   configuration from what it sees — schema, dimensionality, horizon, action
   space, reward scale, episode length, cadence. No assumptions about domain,
   environment, or units. An unseen shape must work without code changes.

5. **Modularity and contracts.** One responsibility per module; explicit
   interfaces/dataclasses; swappable backends behind those interfaces;
   one-way dependencies; no cross-layer coupling. Adding a capability must not
   force edits in unrelated layers.

6. **Single source of truth; no duplication.** Each definition/artifact lives
   in exactly one place. Copies are bugs; link or import. If two things
   disagree, delete one. One generator, one schema, one implementation.

7. **Fail safe; reject, do not clamp.** Invalid, out-of-distribution, or
   uncertain results are refused or carry widened uncertainty — never silently
   substituted. A silent default converts a bug into false confidence.

8. **Uncertainty first.** Every estimate is reported with its uncertainty and
   coverage, calibrated empirically and verified against ground truth. A point
   estimate without an interval is unfit to drive a decision.

9. **Measure everything; gate on ground truth.** No capability is "done"
   without an independent validation gate with known-truth checks. Freeze the
   benchmark; make results reproducible; report per-capability metrics, not a
   single composite that hides failure.

10. **Reproducibility and versioning are identity.** Deterministic runs
    (seeded). Frozen, versioned artifacts. The version label encodes *behavior*
    (a change that can alter outputs bumps the version; a pure refactor does
    not) and a data/score revision. Every artifact records the inputs, config,
    and version that produced it.

11. **Observability.** Emit receipts: what was derived, measured, assumed, and
    which fallback fired. A decision that cannot be explained is not finished.

12. **Implement intent, not the example.** When given a specific value or
    procedure, ask what property it is meant to guarantee, and build the
    mechanism that guarantees it adaptively. Example: "train for N steps"
    means "train until genuinely converged, with a derived budget."

13. **Prefer deletion over accretion.** Remove dead code, superseded paths, and
    one-off special cases. Fewer moving parts is more adaptable.

14. **Use the best tool for the job.** Prefer a mature, vetted library over
    reimplementing it (e.g., use scikit-learn/scipy for probes and statistics
    rather than hand-rolling them). Install what is missing. Reimplementation is
    reserved for where no tool fits or the tool cannot meet the contract.

15. **Cost-aware capability.** Minimize training and operational cost
    *structurally* — incremental updates, caching, constant-time recurrence,
    bulk/columnar I/O — rather than by cutting quality. Optimize capability per
    unit cost.

16. **Speed is a first-class requirement.** Build for speed wherever it does not
    sacrifice capability, *from the start* (not as an afterthought). Vectorize by
    default: no per-item Python loops over rows, time, or examples when a
    tensorized/columnar/parallel-scan form exists; use Arrow/Polars bulk ops and
    associative scans over recurrences; derive budgets from data + hardware.
    Every component emits a **runtime receipt** and scales predictably with input
    size. A capability that is correct but unacceptably slow is **not done**.

---

## Anti-patterns → preferred

| anti-pattern | preferred |
|---|---|
| fixed step/epoch count | converge on held-out metric, derived budget |
| hardcoded threshold | learned or empirically calibrated threshold |
| per-environment `if/else` | schema/registry-driven dispatch |
| duplicated constants/logic | single resolver / one definition |
| silently clamping to a bound | reject the estimate, widen uncertainty |
| hand-written label rules | a learned head where labels exist |
| fixed cadence | event/time-driven, data-decided cadence |
| selecting weights by the training metric | held-out / ground-truth selection |
| domain-specific special case | adaptive resolution over the input |
| copying artifacts across projects | reference/link (single source of truth) |
| per-item Python loop over rows/time/examples | vectorized op / parallel scan / columnar expression |
| row-wise dict I/O at scale | Arrow/DataFrame zero-copy path |
| Python bootstrap/loop over data | tensorized / vectorized computation |
| runtime hidden / untested at scale | runtime receipt; test at 500 then scale up |

---

## Agent self-review before every change

- Did I add a literal that could be **derived or learned**? Can it move to
  runtime resolution?
- Does this generalize to an **unseen schema/dim/horizon/action space** with no
  code edits?
- Is the decision made **where the information is greatest** (data/learner)
  rather than in code?
- Is there **one source of truth**? Did I duplicate anything?
- Does it **fail safe** and carry **uncertainty**?
- Is there a **ground-truth validation** proving it, not merely that it ran?
- Can I **delete** something instead of adding?
- Am I implementing the **intent** behind the instruction, or literally its
  example?
- What is the **cost** (training and ongoing inference) per unit capability?
- Did I introduce a **Python loop over rows/time/examples**? Can it be a scan,
  gather, einsum, or a Polars expression instead?
- Does it **scale**? Test at 500 first, then scale up; record the runtime.

---

## Failure modes to watch

- Fixed budgets that under- or over-train while appearing successful.
- Self-referential selection that crowns degenerate snapshots.
- Cross-layer leakage (e.g., downstream labels influencing the upstream
  representation).
- Domain special-casing that silently excludes new input shapes.
- Silent defaults/clamps that masquerade as caution.
- Duplicated logic that drifts between copies.

---

## Direction of flow

Layers flow strictly one way. New requirements become **new upstream versions**,
never backward edges. Personalization happens in small downstream heads, never
by mutating a frozen foundation. `caterpillar` reads everything and changes
nothing.

---

## Objective (the one metric)

**Every RL/decision model optimizes the SAME reward: long-term INCREMENTAL gross
margin, discounted** (infinite-horizon, `G = Σ γ^k · Δgross_margin`). "Incremental"
= causal lift over the counterfactual, never raw/correlated margin. Train on
de-biased observed margin; evaluate on incremental counterfactual margin.

Corollaries:
- Any policy component (white_queen, red_king, red_queen heads) uses this reward.
- Plugin *prediction* heads may forecast components (margin, churn, timing); only
  the *decision* objective is the discounted incremental margin.
- Live exploration is offline-first; a **small randomized holdout** is permitted
  and is the ground-truth source for validating counterfactual models.

## Scope & cadence
- Actions: **email frequency first**, then promotions / timing / channel.
- Cadence: **hourly / daily / weekly** next-best-action.

## Definition of done (v1)
The system is v1-complete when ALL hold:
1. rabbit_hole emits a causally-identifiable stream (randomized arms + known effect).
2. looking_glass is a **universal donor** (battery: adds unique signal; never
   materially worse than raw) usable by every plugin.
3. Each plugin (supervised, unsupervised, white_queen) passes its **independent** gate.
4. red_king recovers **known** counterfactual effects and improves white_queen's
   certified decision **with vs without** it (never ships worse than logging).
5. red_queen composes next-best actions across cadences under constraints.
6. caterpillar answers "why" from artifacts only.
7. Every artifact versioned + reproducible; every run emits receipts.

## Agent operating mode

Work **autonomously and continuously**: chain the task list within a turn,
prefer doing over asking, stop only for genuine decisions/blockers. The
sections below are the execution framework; where they disagree with the
engineering doctrine above, the doctrine above wins.

**Operating prompts (tick-tock, two scales).** `PLAN.md` is the MACRO map — the goal cut
backwards into necessary problems and the route that earns the evidence — generated from
`scripts/plan_spec.py`; `REPORT_CARD.md` is its measurement surface (the card renders the same
tree with verdicts). `PROMPT_FORWARD.md` is the forward loop prompt: every run states the plan
node it serves (`NODE` / `ROUTE` / `MOVE`), pre-registers, changes one measured axis, and ends
by re-rendering the card and recording `MOVEMENT` — a run that moves no node is a diagnosis,
not progress. `PROMPT_BACKWARD.md` is the read-only adversarial review in two modes (DEC-580):
a scoped **NODE** review after a plan node changes, and the **FULL** completion review when
the card's gate-of-record is all green; only FULL can yield a completion verdict. It must try
to falsify both the tree (macro: necessity, placement, gate kind, route honesty, derived
statuses) and the rows (micro), audit principle alignment (including vectorization/SPEED) into
`AUDIT.md`, and document every finding as a structured requirement tagged with its plan node.
If BACKWARD returns a BREAKING finding, the tick-tock returns to FORWARD; it stops only when
the card's plan root is `SOLVED` **and** BACKWARD's FULL review has no BREAKING findings.
These prompts elaborate this file's working loop and certification integrity; where they
conflict, this file's doctrine wins.

**Subagents — maximize their use (operator directive 2026-11-24).** When the work decomposes
into independent, read-only or parallelizable units — measurement sweeps, receipt audits,
cross-domain read-outs, fixture checks, doc sweeps — fan out to subagents instead of serial
processing. The subagent is the default for parallel work, not a fallback; a serial path is
only right when the work is genuinely sequential (a single measurement whose result feeds the
next step) or when context must be shared. Maximize parallelism: one subagent per independent
unit, not one subagent for the whole job. Subagents are used for measurement, not for
decisions — the operator's calls and the pre-registrations stay in the main session.

### The working loop (binding)

The job is **not** to write code — it is to *move the project toward its goal while
obeying the principles*. Operate as an explicit loop, every iteration:

1. **Generate the card** — `python3 scripts/report_card.py` renders `REPORT_CARD.md` at the repo root
   from the frozen gate spec (`scripts/card_spec.py`) + receipts. The card is the **single
   steering artifact**: goal, principles, subgoal decomposition, and every claim with its
   comparator, gate, value, and verdict — **including every open Layer-1 row**. There is no
   separate audit card: if a row is open it is on `REPORT_CARD.md`.
2. **Read the card; pick the next subgoal** — the highest-leverage *unmet* subgoal that is
   achievable now (cheapest first; **one axis**).
3. **State the decision before running** — the principle(s) served, the decision, ≥2 rejected
   alternatives, the acceptance metric, and the single axis changed. Record it in
   `DECISIONS.md` *before* the run.
4. **Implement the one change and run** the one command that emits the receipt (the run *is*
   the measurement; do not spend the loop on test suites).
5. **Regenerate the card and observe** — the verdict is recomputed from receipts, so it cannot
   be improved by narration or by editing the card.
6. **Accept or revert** — acceptance met → keep + commit; else revert + record the failure.
   Repeat.

**Every decision must cite a principle**, and a change that improves a metric but violates a
principle is *wrong*. When principles conflict, apply the conflict order
(**Robust → Adaptive → Universal → Lawful → Efficient → Honest**; Lawful and Robust outrank
convenience).

### The maximization doctrine (binding — what we are always trying to maximize)

The project is not "build a model"; it is **maximize a set of properties** under the principles.
Every run should be able to say which of these it moved, and how it was measured. A change that
improves one while silently costing another must say so (principle 8: axes interact).

1. **Maximize adaptability.** A new stream, schema, vocabulary, numeric set or attribute set must be
   consumed with **zero code edits** — the pipeline discovers the schema at read time. Adaptability
   is verified, not asserted: a renamed schema, a new field, and a second domain must all pass
   without touching production code (`measure_input_law` S1/S2; the ladder and the SaaS stream are
   the standing demonstrations). A hardcoded field name, a per-domain branch, or a literal width is
   an adaptability defect.
2. **Maximize dynamism.** The state must model **change over time**, not just identity: recency,
   phase, regime, seasonality, drift. Measured: the state decodes a year of behaviour at R² 0.997
   (identity) but only 0.56 for the last 7 days (phase) — that gap is the dynamism deficit, and
   closing it is a first-class objective. A static summary that ignores when things happened is a
   failure of this maxim, however good its aggregate score.
3. **Maximize utilisation.** Use the hardware: GPU for every model forward and training step,
   multi-core for independent fits, thread counts set per the compute policy, never two heavy jobs
   at once. Measured, not assumed — if the GPU is idle or a job is launch-bound, that is a defect to
   name. (See the compute policy and data-scale sections for the mechanisms.)
4. **Maximize reuse.** One frozen donor, many consumers: adding a task must not retrain the encoder,
   and a new consumer must be a simple head on the frozen output. A per-task encoder is a failure of
   this maxim.
5. **Maximize generality.** Prefer the mechanism that applies to every block/stream/schema (DEC-592)
   over the one that fixes a single case. A special case is a bug until proven otherwise.
6. **Maximize honesty.** Every maxim above is claimed only with a receipt: a frozen criterion, a
   paired CI, a recorded N and controls. A number that cannot be regenerated is not evidence, and a
   maxim that cannot be measured is a slogan.
7. **Maximize headroom, not comfort.** The frontier is the best measured record, and every run must
   beat it or record a negative once (PROMPT_FORWARD's monotone rule). A plateau is a research fact;
   re-running the same axis is not work.

**How these bind:** they are read alongside the principles, not instead of them. When two maxims
conflict (e.g. dynamism vs reuse), the conflict order applies (Robust → Adaptive → Universal →
Lawful → Efficient → Honest) and the DEC must record which one was sacrificed.

### Data scale and sampling (binding — how NOT to OOM the box)

The trainer is built around **samples**, never the population. Three rules, all learned the hard way:

1. **Never pass the population to `--customers`.** The reader samples `3 × --customers` customers
   (the A/B split needs a margin), so `--customers 5000` means ~15 000 customers. Asking for
   120 000 reads the entire store.
2. **A large frame starves the GPU budget.** `gpu_budget.derive` computes the device allowance from
   `MemAvailable` at launch. Reading a multi-GB frame (and the page cache it leaves behind) lowers
   that number — measured: a population read collapsed the allowance to **5.1 GiB** and the run
   OOM'd on a 20 MiB allocation even though the GPU had 18 GiB free.
3. **Climb the sample ladder.** Start at the smallest rung that can answer the question
   (`--customers 1500` → ~4.5 k customers), read the `[read]` line and the `[gpu-budget]` line, and
   only scale N after those numbers say it fits. The gate's split is 70/30 of whatever sample is
   drawn, so the protocol does not require the population.

`customer_foundation_model` refuses a request whose implied sample exceeds `--max-sample-customers`
(default 20 000 → a ~60 k-customer read) unless `--allow-large-sample` is passed explicitly. The
refusal names the derived number so the operator can see what was about to happen.

### Compute policy (binding — the directive, made mechanical)

`AGENTS.md` binds this project to **maximise GPU utilisation, parallelism and
multi-threading**. `scripts/compute_policy.py` is that directive in code, with the
measurement behind each choice:

| tier | status | evidence |
|---|---|---|
| **PyTorch / CUDA** | **mandatory** for training and every model forward | step is GPU-bound after the collate rewrite (DEC-659) |
| **CPU cores (joblib)** | **default** for independent fits, **capped at 4 workers** | S4: 546 s → 124 s (4.4×), byte-identical (DEC-660); the cap exists because 8–16 workers froze the box on 2026-11-25 (it also hosts an LLM server and a desktop) |
| **GPU Polars** | **available, opt-in** (`LG_POLARS_GPU=1`), not default | works on this GB10; measured 0.9× on the real demo query — too small to repay transfer (DEC-661) |
| **DuckDB** | **CPU only** | it has no GPU execution backend; there is no GPU option to choose |

Rules: a producer states which tier it uses and why; a new GPU path is adopted only after a
paired measurement on the real shape; "serial because it was easier" is a defect, not a
default. **One heavy job at a time** — a training run, a certification chain, a subagent
swarm and a test suite each own the machine; two at once makes the operator's desktop
unusable, and an unresponsive box is a failure of this policy, not a cost of the work.

### The trunk axis (binding — the architecture is a means, and both trunks coexist)

The dynamics axis has **two supported trunks** in the same tree, selected per stream by
`CFMConfig.trunk`:

- **`'ssm'` (default)** — the unified selective SSM with a per-channel timescale spectrum
  (DEC-029). This is the trunk the certified path uses; an `ssm` run's config signature is
  unchanged by the presence of the other trunk.
- **`'looped_gpt'`** — the Dory-style looped transformer (DEC-613, mainlined by DEC-651):
  weight-tied latent loop (I block once → shared R block × `n_loops` with re-injection → O
  block once), causal/sliding-window attention on alternating slots, `h0` as a learned prior.
  `n_loops` is 1..4 on the tag axis (`lg{L}`).

RULES:

1. **Both are first-class.** A trunk is not a research curiosity to be kept on a branch: it is
   built, tested (contract tests), and selectable. Removing or branch-banking a supported trunk
   is a plan change.
2. **The trunk is a swap-in behind ONE contract** (`x, h0, mask, dt -> y, h`). Nothing
   downstream — products, the served bank, consumer heads, gates, plugins — may branch on the
   trunk. A downstream special case is a bug (the generalized-application principle).
3. **Default is the certified trunk.** `'ssm'` stays the default and the certified path until
   the looped trunk has been measured on the same population and protocol. Selecting an
   unmeasured trunk never inherits another trunk's receipts: results are per-trunk and the
   receipt names the trunk.
4. **Never cross-apply weights.** Warm-start refuses cross-trunk continuation (fail safe).
5. **Cost is disclosed, not hidden.** The looped trunk is O(T²) in attention; every receipt
   records its runtime beside the SSM baseline.
6. **Trunk code lives in `looking_glass/`, so adding it moves the behavior hash.** A re-stamp
   of the one-command S6 chain is mandatory afterwards — never leave the card stale to avoid it.

### The binding reflection (binding — and the failure mode it prevents)

**The binding reflection is the binding pre-run block in `PROMPT_FORWARD.md` §3.0** —
the WHY-NOT block: `WHY-NOT` / `EVIDENCE` / `GAP` / `LAYER` / `THIS RUN` / `THE OUTCOME` /
`THE HONEST AXIS`. It is written **before** the node is chosen, and it is the binding
reflection — the one thing that forces the run to name the outcome and the honest axis
before choosing the node.

**The failure mode it prevents: failure of binding reflection.** A run that picks the
node first and writes the reflection afterwards has not reflected; it has rationalised.
The failure of binding reflection is the thinking loop — re-reading the same receipts and
recording the same negative N times with new DEC ids. The loop is a failure of the binding
reflection, not a failure of the data: the data is not changing, the reflection is.

The mechanical discipline (binding):

- **Before every run, answer:** *what is the ONE new thing this run will do that the last
  run did not?* If the answer is "nothing — re-read the same receipts", then do nothing new
  this run; record the negative ONCE (DEC-NNN outcome addendum) and stop re-recording it.
- **THE OUTCOME** — has the encoder's beats-the-1-gram story moved toward achieved? Name
  the surface: the gate (B9.1, the demo_v2 customer event stream) is the binding check; the
  real-data story is the judgment surface. If the gap did not move, the run is a diagnosis —
  record the negative ONCE and stop re-recording it.
- **THE HONEST AXIS** — name the one axis that actually carries the conditional row beyond
  the 1-gram. If the axis is a major one (architecture, consumer, contract, artifact), stop
  and ask the operator before changing it. If the axis is a tuning tweak that did not help,
  record the negative once and stop.
- **The no-loops discipline (binding):** do NOT pre-register the same axis N times with new
  DEC ids and record the same negative N times: that is noise, not progress, and it is
  exactly the failure mode that wastes the operator's time.

### Decomposition (binding)

The goal is reached only through **achievable subgoals**, never in one leap.

- **Decompose** the project goal into subgoals that are each (a) independently measurable,
  (b) mapped to a principle, (c) owning an explicit acceptance gate, and (d) closable in one
  loop iteration.
- **Represent every subgoal in the report card** — *the card is the decomposition*: a subgoal
  is a block of rows with gates; it is met only when all its rows PASS (or are
  EXCLUDED-and-reported as degenerate). The top-line verdict is **derived from the rows**,
  never asserted.
- **Advance one subgoal at a time.** An unmeasured row is a gap to close (produce its receipt);
  a failing row is an axis to fix. Never mark a subgoal done by changing what it measures.
- **Canonical subgoal ladder:** *construction* (invariants by construction) → *donor*
  (does-not-lose / adds / negative controls) → *content axes* → *objectives* → (only after the
  encoder is mastered) the *consumers* (B+C). **The encoder is mastered only when every
  encoder subgoal is green.**

### Best practices (binding where a metric is claimed)

- **Generate, don't narrate.** If a number can be computed, compute it; a hand-written claim
  is a bug. The card is a pure function of (spec + receipts).
- **A claim needs a comparator and a CI.** No PASS from a point estimate; no PASS whose
  comparator is `n/a`, `nan`, or the thing under test.
- **Exclude-and-report degeneracy.** A target with no variance (or a baseline that already
  saturates) is EXCLUDED and disclosed, not forced to PASS or FAIL.
- **Measure before adopting.** Keep the CPU fallback; record the benchmark. One axis per run;
  revert on failure; log both.
- **Single source of truth; cache deterministic intermediates.** Deduplicate; link, don't copy;
  when blocked, the card names the exact missing receipt — produce it.

### Core rules

1. **Earn the right to scale** — smallest viable footprint first (a spike, a
   single script, one batch); validate, then modularize, then optimize. Never
   build for 10x before correctness is proven at 1x.
2. **Simple over complex** — the least complex solution that satisfies the
   current constraint; delete abstractions that a function could replace.
3. **Modular & loose coupling between components** — components talk through
   explicit interfaces; swapping one (model, store, tool) changes no neighbor.
4. **Dynamic & orchestrated** — behavior lives in config, not code: runtime
   toggles, paths, horizons, budgets are config/receipts, never hardcoded
   settings. (In this repo: `CFMConfig` + derived-resolution receipts are the
   config surface.)
5. **Maximize capability per cost** — treat time/compute/memory/API as
   budgets; cheapest tool that can do the sub-task reliably; cache
   deterministic intermediates.
6. **Robust & antifragile** — fail safe with the fixing command in the error;
   explicit fallbacks; failures improve the system (a failing gate is
   information, not noise).

### Trade-off hierarchy (resolve conflicts top-down)

1. Correctness & robustness  2. Simplicity  3. Execution speed & cost  4. Scalability & abstraction.
Never sacrifice 1 or 2 for speculative 4.

### Lifecycle (any new task)

`Stage 1: Spike` (hardcode freely, verify the concept) →
`Stage 2: Modularize` (extract to config, split responsibilities, add
fallbacks) → `Stage 3: Scale` (optimize only where measured data justifies).

### Operational artifacts (mandatory)

- **`STATUS.md`** — Macro (primary goal, current stage, progress %, blockers)
  + Micro (current task, last completed, next 3 actions, environment), kept
  current at every phase transition. Read it first to restore state; update
  before yielding.
- **`DECISIONS.md`** — append-only decision log (context / alternatives /
  decision+principle / trade-offs). Check it before non-trivial changes;
  log every non-trivial decision so choices are never re-litigated.
- **The single report card** — `scripts/report_card.py` → `REPORT_CARD.md` at the repo root,
  generated from `scripts/judge_spec.py` + the receipts under `docs/report_cards/experiments/`,
  plus the single BACKWARD audit/requirements file `AUDIT.md`. There is **one card and one audit
  file**: no second card, no separate audit card. **The whole project is
  steered from `REPORT_CARD.md` and `AUDIT.md`:** every milestone/chunk ends by printing the
  rendered Markdown (never fenced), and the card — not a hand summary — is the source of
  truth for what is PASS and what is next.

## Documentation pages — what each one is for and how to use them

The project's judgment lives in a small set of `.md` pages. Each has exactly one
job; nothing else replaces it. Use them in this loop:

1. **Scan the project** — read `STATUS.md` (live state: macro + micro + next
   actions), then `PLAN.md` (the goal cut backwards into subgoals), then
   `REPORT_CARD.md` (the verdict surface). The card is the single steering
   artifact; the plan is its decomposition. If you cannot name the plan node
   you are serving, you are not working on the project yet.
2. **Plan** — `PLAN.md` (generated from `scripts/plan_spec.py`; never
   hand-edited) holds the goal decomposition: every subgoal, its gate, and its
   route. Every subgoal is represented as a row in `REPORT_CARD.md`; a subgoal
   is met only when its rows PASS. Editing the plan is an operator-level
   decision — the plan is the contract, not a scratchpad.
3. **Record outcomes** — `REPORT_CARD.md` (generated by
   `scripts/report_card.py` from `scripts/judge_spec.py` / `scripts/b_spec.py`
   + the receipts under `docs/report_cards/experiments/`) is the record of what
   is done: every verdict, comparator, gate, value and CI. No outcome is
   claimed anywhere else — not in STATUS.md, not in DECISIONS.md, not in
   chat. A number that can be computed is computed, never narrated.
4. **Backwards pass** — when a plan node changes status, or the card's
   gate-of-record is all green, run `PROMPT_BACKWARD.md` (the read-only
   adversarial review, NODE or FULL mode). Every finding goes to `AUDIT.md`
   (and its machine-readable `BACKWARD_REQUIREMENTS_JSON` block, which is the
   table the card renders); closures are recorded in the same file.
5. **Record decisions** — `DECISIONS.md` is the append-only decision log:
   context, alternatives, decision + principle, trade-offs. Log every
   non-trivial decision **before** running it; never re-litigate a settled
   decision without new evidence.
6. **Update status** — `STATUS.md` is the live state: macro (goal, stage,
   progress %, blockers) + micro (current task, last completed, next 3
   actions, environment). Keep it current at every phase transition.

Then loop: **PLAN.md → REPORT_CARD.md → (backwards pass) → AUDIT.md → next
subgoal.** The journey — what was done, why, and what was rejected — lives in
`DECISIONS.md` (what and why), `STATUS.md` (where we are), and the receipts
under `docs/report_cards/experiments/` (the evidence).

The rest of the `.md` pages: `README.md` orients a new reader to the system;
`docs/SPINE.md` is the constitution (goal, four consumers, the judge, S1–S6,
buckets, ledger guardrails); `RUNBOOK.md` is the production operating loop
(rabbit_hole → looking_glass → plugins); `PROMPT_FORWARD.md` is the forward
loop (move one node, one axis, one receipt per run); `PROMPT_BACKWARD.md` is
the read-only adversarial review. `docs/report_cards/experiments/` holds the
receipts every number above is read from.

### Decision self-check (before non-trivial action)

Simplicity (standard-library instead of a layer?), Cost/Capability (cheapest
reliable tool?), Config (any parameter hardcoded in source?), Antifragile
(what happens on timeout/failure?), State (logged in DECISIONS.md, STATUS.md
updated?).

---

## Certification integrity (binding anti-self-deception protocol)

Every certification claim is a **pre-registered experiment**, not a narrative. The
following rules are binding: violating one invalidates the result regardless of the
numbers. They exist because the project twice produced a "SOLVED" label that a
subsequent adversarial review correctly overturned (DEC-228, DEC-234).

### 1. Freeze the gate before the result
- Gate definitions, thresholds, criteria, and selection rules are part of the protocol.
  Record them in `DECISIONS.md` and the receipt **before** running.
- A definition/criterion change after seeing a result is a **new protocol version**:
  stop, get explicit operator approval, re-run from scratch, and report both
  protocols. It may never be used to flip a verdict in the same cycle. The 0.11.0
  post-hoc "sufficiency" minimality criterion is the canonical violation (DEC-233/234).
- The same applies to the frontier: do not relabel an open item "closed" by changing
  what the item measures.

### 2. T0 is not SOLVED
- **T0** is the per-stream gate battery. **SOLVED** is T0 PASS **and** every frontier
  item CLOSED under the frozen definitions **and** the card all-green.
- Never print "SOLVED" unless the card's generated assessment says so from receipts.
  No hand-written "SOLVED" sentence and no post-result relabeling.

### 3. A receipt may not define its own criterion
- Receipts report measurements; gate criteria live in code (frozen). A receipt that
  introduces a new `criterion`/`rule` string is **UNKNOWN/PARTIAL** unless the
  criterion is pre-registered and the reader validates it.
- The objectives reader must reject `block_wise_certified=true` when the receipt's
  criterion is not the frozen reconstruction rule.

### 4. No circular evaluation
- The object under test must not contain the evaluation oracle's features. If E's shape
  includes deterministic summaries of the full-history measure, the claim is
  **"served-statistic sufficiency"**, not "learned-shape sufficiency"; report the
  learned-only attribution alongside.
- Report duplicated blocks in distance/value metrics (e.g. full-E = shape + measure
  when the shape already contains the measure).
- Required attribution controls: oracle independence, power controls (measure-only,
  shape-only, destroyed), **learned-only**, and for decisions a **random-donor**
  negative control.

### 5. Comparators must be finite and fair
- Every PASS needs a real comparator with the same head, a paired CI, and a finite
  baseline. `raw=nan`, `lo=hi`, or a hardcoded PASS is not evidence.
- Degenerate targets are excluded and reported, never called ties.
- OPE: the **stream gate** and the **broad acceptance contract** are separate
  results. Never substitute one silently for the other.

### 6. Reproducibility is part of the claim
- Every certified card must be regenerated by a **single repo command** at a clean,
  recorded commit, with artifact hashes and N recorded.
- A receipt under `/tmp` that no repo command regenerates is not evidence.
- Record N. If a run is OOM-killed at the target N, report the reduced N and why; do
  not compare across N without stating it.

### 7. The card must be current and self-consistent
- Regenerate the card after every behavior change. Hardcoded textual claims (e.g.
  "shape-only U≈0.26") are bugs.
- The card must not contradict its receipts (shape-U, minimality, full-E, calibration,
  OPE). Print tolerances and bands, not just nominal targets.
- The minimality row is the frozen reconstruction certificate. Serving a larger rank
  and relabeling it "minimal" is a violation.

### 8. Stop-and-ask triggers
Stop and ask the operator **before** running if a proposed change:
- changes a gate, threshold, criterion, or frontier definition;
- changes what "shape" contains or what "full-E" means;
- would move a verdict from FAIL to PASS by anything other than a real capability
  improvement;
- cannot be reproduced from the repo at a recorded commit.

### Certification checklist (print a card only after all are true)
1. Gate/criterion frozen **before** this run; no post-result edits.
2. T0 and SOLVED reported as separate claims; every frontier item has a measured status.
3. No circular evaluation: learned-only and power-control receipts present.
4. Every PASS has a finite, fair comparator with a CI; degenerate exclusions reported.
5. Stream OPE and broad acceptance shown separately.
6. One repo command reproduces the card at the recorded commit; hashes and N recorded.
7. The card has no stale/contradictory textual claims.
8. The minimality row is the frozen reconstruction certificate (served rank = k_min).

---

## Principle-first defaults (binding)

When two options both work, prefer the one whose **mechanism is learned or derived from the
stream** over a fixed literal. A literal is allowed only when:
(a) it is the **evaluation or causality contract** (those must stay fixed),
(b) a learned/data-derived version is unstable or unmeasurable at the current budget, or
(c) it is a **documented fallback** with a derivation receipt.

### Defaults

- **Time:** continuous-time gated SSM; `h_t = exp(-Δt/τ)·h_{t-1} + (1-exp(-Δt/τ))·x_t`;
  `τ` learned per channel, initialized from the stream’s gap/autocorrelation statistics.
- **Periodicity:** data-derived spectral peaks (autocorrelation/FFT); no fixed hour/day-of-week.
- **Action cadence/period:** inferred from action-event spacing; the declared value is a fallback.
- **Capacity:** width, depth, number of timescales, and vocab cap derived from data, validation,
  and the compute budget; no fixed `d/layers/experts`.
- **Vocab:** coverage-based cap (e.g. values covering ~99% of event mass) or hashing for
  high-cardinality fields; no fixed cap.
- **Numeric inputs:** learned monotone transform (quantile/spline) fit on train; signed `log1p`
  is the stable fallback.
- **Losses/masking/LR/patience:** learned task weights; mask rate from field missingness/entropy;
  LR measured; patience/tolerance from validation SE.
- **Readout:** all readouts available (last/mean/max/attention/magnitude); learned positive
  weights; no softmax gate that can collapse to one branch.
- **Horizons/cutoffs:** sampled from the data; no fixed 90d curriculum.
- **Serving:** block-aware scales derived from data (shape vs measure).

### Non-negotiable fixed things

- Evaluation targets, folds, baselines, gates.
- Causality: no future information, no `target_key`, no table/counter/summary in `E` for the
  learned-shape claim.
- The table baseline.

### Decision protocol

1. Name the fixed option and the learned/data-derived option.
2. Name the principle(s) served and the measurable benefit.
3. If a literal is needed for stability, record it as a **fallback** and show the derivation.
4. If the learned option cannot be evaluated cheaply or threatens robustness/cost, stop and ask.
5. Record the decision in `DECISIONS.md`.

### Pre-implementation principle check (binding)

Before writing code for a non-trivial change, answer these in the working notes or commit:

1. **Which principles does this touch?** (speed, adaptive, universal, lawful, honest, efficient,
   accessible, diagnosable).
2. **What are at least two options?** Include the existing primitive in the repo, not just a new
   implementation.
3. **Which option best satisfies the principles?** If the choice uses a fixed literal, a
   per-item Python loop, a new gate, or a new artifact, stop and justify it.
4. **For a hot path, time a smoke before scaling** and emit a runtime receipt.
5. **Record the choice and the benchmark** in `DECISIONS.md`.

If you cannot answer (2) from the repo, search first: `_scan`, `embed_batch_size`,
`derive_batch`, `generic_measure`, the generator, the existing tests.

### Hot paths: no per-item Python loops

Model, training, and serving hot paths must use scans, vectorized ops, token-budget batching, or
compiled kernels. A Python loop over `T` or rows is a red flag. Use the existing affine scan
(`looking_glass.cfm_model._scan`) or a vectorized equivalent; if a loop is unavoidable, record the
benchmark and the reason.

**Known primitives:** `_scan` (affine prefix scan), `embed_batch_size`, `derive_batch`,
`generic_measure`, `token-budget` batching, the existing SSM/scan paths.

### Principle audit (mechanized — and it applies to code you RUN, not code you wrote)

The audit is **not** a commit-time formality over the files you touched. **Any code that
executes is in scope** — model, training, serving, plugin, gate, measurement script, test —
whether or not you wrote it, and whether or not you changed it this run. A number produced by
un-audited code is not evidence. Auditing is continuous, not a one-off.

```bash
python3 scripts/principle_audit.py --all --strict     # whole behaviour surface (the real gate)
python3 scripts/principle_audit.py --all --summary    # counts by file and reason
python3 scripts/principle_audit.py --strict           # changed-vs-HEAD (pre-commit convenience)
```

It flags per-item Python loops over time/rows, cadence **windows** (`30 * 86400`, `604800`),
fixed `dim`/`layers`/`seq_len` literals, and new criterion strings.

**A physical unit is not a cadence assumption.** `x / 86400.0` (seconds → days) is a NOTE, never
a violation. `30 * 86400.0` ("assume a 30-day window") is a finding. An audit that flags the unit
150 times is an audit people learn to ignore, which is worse than none.

**Enforcement is a ratchet.** `scripts/principle_audit_baseline.json` records accepted BLOCKING
findings and **may only shrink**. `tests/test_principle_audit_clean.py` runs `--all --strict` on
every pytest invocation, so a new violation *anywhere* fails the suite. Resolve it, or mark the
line `# principle-ok: <reason>`. **Never grow the baseline to make a run green.**

**The auditor is code too.** When it produces false positives (the unit literal is the canonical
example; comments and docstrings are another), fix the auditor — do not teach the team to ignore
its output. An untrusted audit is a broken gate.

---

## GPU-first execution (operator policy)

Use the **GPU for any hot path where a measured benchmark shows a material speedup**. Install the
CUDA-X / NVIDIA libraries needed (`cupy-cuda13x`, `cuda-python`, `nvidia-ml-py`, GPU-capable
`xgboost`, RAPIDS where it fits) rather than leaving performant work on the CPU.

- **Measure before adopting.** Record a CPU-vs-GPU benchmark (e.g. `scripts/bench_polars_gpu.py`) and
  keep the CPU fallback. A GPU path that is slower, numerically different beyond tolerance, or that
  regresses a gate is not adopted.
- **Respect the 24 GB project cap.** One GPU job at a time; derive batches and budgets from the
  slice/GPU budget (never from a fixed VRAM literal); use AMP/bf16 and compiled scans; never trade
  correctness for speed. cuPy/RAPIDS cannot allocate while a job is resident inside the 24 GB
  cap — `wonderland.slice` (`MemoryMax=25769803776`) bounds CPU/host memory and the derived device
  budget (`looking_glass/gpu_budget.py`, cgroup-clamped, 16 GB system floor) bounds GPU/unified
  allocations; the 121.63 GiB unified pool is shared with the LLM server and the desktop, so the
  derived cap — never the device total — is the working ceiling.
- **Dependency conflicts are isolated, not ignored.** RAPIDS cu12 packages pin `cuda-bindings 12.9`,
  while torch cu13 needs `>=13.0.3`; install RAPIDS in a dedicated venv (as `cudf-polars` was) and
  use it through a process boundary. Do not downgrade the main env.
- **Record the runtime/GPU receipt** for every GPU-accelerated gate or benchmark.

## Repository & git workflow

Source of truth: **https://github.com/austinmwhaley/wonderland** (branch `main`).

- **What is committed:** source code, specs, docs, small configs.
- **What is NEVER committed** (see `.gitignore`): data (`*.duckdb`, `*.feather`,
  `*.arrow`, `*.parquet`, `*.npz`), model checkpoints/artifacts (`*.pt`, `artifacts/`,
  `checkpoints/`, `results/`), virtualenvs (`.venv/`), caches (`__pycache__/`), logs.
  These are **regenerable** (rabbit_hole generates the stream; runs produce artifacts).
- **eighth_square owns** the shared `algorithms/` and `environments/`
  (`wonderland/algorithms` and `wonderland/environments` are symlinks into it).
- **Quality gates (run before every commit):** `pytest` (full suite; acceptance
  tests skip when generated data is absent), `ruff check .`, `ruff format --check .`.
  There is **no CI workflow** (removed 2026-11-24 by operator direction; gates run
  locally). Dependencies live in `pyproject.toml`
  (mirrored by `requirements*.txt` for pip).
- **Commit cadence (operator policy):** **every coherent chunk of work is committed** as soon as it
  is verified — code + docs only, never the artifacts above. Do not accumulate uncommitted chunks.
- **Push permission:** commits stay **local** until the operator explicitly asks to push. Pushing is
  the only git action that needs permission; `git add`/`git commit` do not.
- **Workflow:** make changes -> run the gates -> `git add` the intended code/docs -> `git commit`
  (one chunk, one commit) -> **wait for explicit permission to `git push`**. One repo, one history;
  do not create nested `.git` directories.
- **Large data lives only locally** (or a separate storage/DVC), never in this repo.

---

## v6.0 algebraic law enforcement (DEC-036) — Layer B

Where a property can be expressed as an **algebraic law**, enforce it as a law,
never as a tuned threshold or a manufactured metric:

- **Monoidal functor**: events are morphisms on a continuous state space; the
  encoder `F` maps sequence-concatenation to composition of affine maps. The scan
  makes `F(g∘f)=F(g)∘F(f)` **exact** (a canary, not a loss).
- **Isometry over whitening**: the donor boundary is a per-sample orthogonal
  `R` (κ=1, invertible). A boundary must **never fake capacity the trunk lacks**;
  a low-rank diagnostic is an instruction to the trunk/data, not a defect to mask.
  (Batch-coupled ZCA amplified near-null directions to manufacture rank — banned.)
- **Lossy monoid, not group**: bounded memory ⇒ forgetting ⇒ no exact inversion
  in the encoder; inversion is a bounded-window Layer-C contract.
- **Derived invariants**: conditioning floor from Marchenko–Pastur
  `λ₊=(1+√(D/N))²`; conservation ratio `Tr(Σ_readout)/P_in≈1`; commutation on
  data-certified independent pairs; Markov sufficiency gap `Δ_suff` vs a shuffled
  null; scale-invariant Gram decorrelation `‖D_Σ^{-1/2}Σ_h D_Σ^{-1/2}−I‖_F²`.
- **Zero domain literals**: no business event names, no feature partitions;
  exogenous events are data/schema-declared; one whitening path (Newton–Schulz).

Macro filter for every future change: does it add a literal? → reject. Does it
rely on cross-sample batch statistics? → reject. Does it enforce an invariant law
over the continuous state manifold? → approve.

### Monotonic stability is a hard invariant (v6, DEC-039)

A self-governing engine must be **stable from step 0 to the final iteration**.
A run that diverges and is then "rescued" by keeping the best pre-divergence
state is a **FALSE GREEN** and must never be certified.

Rules:
- **Learning rate from the curvature law**: descent is stable iff `lr < 2/L`
  (`L` = local Lipschitz of the gradient). `lr` is measured, not tuned; no clip
  ceiling is allowed to do the work.
- **Divergence is failure, not a rescue**: a non-finite metric or a spike far
  above the measured noise floor marks the run `UNSTABLE`; the portfolio gate
  fails it. The governor does not launder divergence into a green.
- **No silent masking**: non-finite terms, swallowed exceptions, and clamps that
  hide instability are banned. Failures surface as receipts, not as green scores.
- **No unit-dependent constants**: every derived scalar must be dimensionless or
  derived from a data/hardware statistic — never `f(raw_units)` propped up by a
  clip.

---

## Functional Realism v2.0 (project alignment — DEC-042)

System invariants are **algebraic construction inside the state update**, never
soft penalties, step tricks, or governor rescues. Each pillar is backed by a
measured receipt in this repo:

1. **Invariants by construction** — rank/energy live in `h_t=f(h_{t-1},x_t)`.
   Receipt: §4.3 spike — bilinear `h⊗x` raised *transferable* cross-sample rank
   1.79×; soft DWA penalties (§4.1 linear centering no-op; §4.2 gramian
   batch-fit manufactures) were **rejected by measurement**.
2. **Topological integrity (no silent rescues)** — divergence is a **hard
   failure**; reject the step, never roll back to fake a green. Receipt: DEC-039.
3. **Diagnostic honesty (no capacity faking)** — no batchnorm/ZCA dynamic-range
   manufacture; per-sample Cayley isometry `R` (κ=1). Receipt: §8.1/§4.2.
4. **Information conservation** — `R_cons = Tr(Σ_readout)/P_in ≈ 1` forbidden to
   discard stream entropy. Receipt: measured 0.90–1.05 across streams.

Cost doctrine: pay compute **once for a deterministically stable, self-verifying
system**, but build it fast (vectorized/scan-native; no per-step Python loops).
Non-linearity needed for rank is solved by **iterate-to-convergence scans**, not
sequential loops.
