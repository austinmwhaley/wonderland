# The task suite — the progress metric

*Generated 2026-12-01T21:42:25+00:00 · commit 348db53 · products `looking_glass/artifacts/customer_v1` · demo `looking_glass/artifacts/customer_v1` · n_A 1371 / n_B 629*

**5/5 tasks beat the traditional baseline.**

| Task | Metric | Foundation | Traditional | Delta | CI | Verdict |
|---|---|---|---|---|---|---|
| y_churn_90 | auc | 0.8275 | 0.6749 | +0.1526 | [+0.1061, +0.1959] | ✅ WIN |
| y_margin_90 | r2 | 0.1687 | -0.0178 | +0.1864 | [+0.0837, +0.2811] | ✅ WIN |
| y_value_90 | r2 | 0.2254 | 0.0515 | +0.1740 | [+0.0937, +0.2581] | ✅ WIN |
| y_orders_90 | r2 | 0.3449 | 0.2517 | +0.0932 | [+0.0176, +0.1672] | ✅ WIN |
| y_next_days_90 | r2 | 0.2551 | 0.1105 | +0.1446 | [+0.0681, +0.2218] | ✅ WIN |

*The foundation arm is the frozen served bank embedding + a standardized ridge head. The traditional arm is GBM on the PATH A wide-table features (the incumbent, no y_* columns). Paired bootstrap CI (N=2000, seed 65537). A WIN means the CI excludes 0 and the delta is ≥ 2× the SE. Frozen before the run.*

**T1 — next-event type** (sanity check): the frozen gate — see REPORT_CARD.md B9.1.
