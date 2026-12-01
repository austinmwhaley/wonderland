# The task suite — the progress metric

*Generated 2026-12-01T17:21:05+00:00 · commit e87ff77 · products `/home/austin_whaley/Documents/Repos/wonderland/looking_glass/artifacts/cfm_v2k_vf2_cert` · demo `/home/austin_whaley/Documents/Repos/wonderland/looking_glass/artifacts/demo_v2` · n_A 3515 / n_B 1485*

**3/5 tasks beat the traditional baseline.**

| Task | Metric | Foundation | Traditional | Delta | CI | Verdict |
|---|---|---|---|---|---|---|
| y_churn_90 | auc | 0.7570 | 0.4993 | +0.2577 | [+0.1657, +0.3453] | ✅ WIN |
| y_margin_90 | r2 | 0.4952 | 0.4691 | +0.0261 | [-0.1095, +0.1811] | tie |
| y_value_90 | r2 | 0.4952 | 0.4689 | +0.0263 | [-0.1106, +0.1839] | tie |
| y_orders_90 | r2 | 0.5146 | 0.4197 | +0.0949 | [+0.0275, +0.1908] | ✅ WIN |
| y_next_days_90 | r2 | 0.1522 | 0.0503 | +0.1019 | [+0.0563, +0.1496] | ✅ WIN |

*The foundation arm is the frozen served bank embedding + a standardized ridge head. The traditional arm is GBM on the PATH A wide-table features (the incumbent, no y_* columns). Paired bootstrap CI (N=2000, seed 65537). A WIN means the CI excludes 0 and the delta is ≥ 2× the SE. Frozen before the run.*

**T1 — next-event type** (sanity check): the frozen gate — see REPORT_CARD.md B9.1.
