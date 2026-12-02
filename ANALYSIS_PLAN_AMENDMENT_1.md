# Amendment 1 to the analysis plan (v1.0)

Written 2 Dec 2026, after a code-check run of the registered model and before any averted-burden, yield, equity or
D3 estimate had been produced or read. Its SHA-256 (line endings normalised to LF) is stored in
ANALYSIS_PLAN_AMENDMENT_1.sha256 and `src/run_all.py` refuses to run if it changes.

## 1. State-year deviation in the cascade models (section 3)

**What was seen.** In a code-check run (2 chains × 300 warm-up × 300 draws), the registered model's posterior
predictive check placed between 14% and 66% of observed State-year counts inside their 95% predictive intervals,
depending on the step. The registered linear predictor (State effect + one year effect common to all States) cannot
represent States whose coverage moved in different directions between 2022 and 2023 (for example, initiation among
eligible contacts rose from 0.21 to 0.38 in Assam and fell from 0.19 to 0.13 in Bihar), so its State-year estimates
were pulled towards a common change, with intervals that were too narrow.

**Change.** Every cascade model (m1, m2, m3, m4, screen, yield, and m4 by age) adds a State-year deviation:
logit p (or log λ) = α + u_s + β_t + e_{s,t}, e_{s,t} ~ Normal(0, τ), τ ~ HalfNormal(1). State-years without data take
e from Normal(0, τ). Priors, years, draws, seed and the convergence rule are unchanged.

**Reporting.** The amended model is primary. The registered model is also run and reported (diagnostics, predictive
check, binding-step counts, averted cases, yield ratio) in `results.json` under `registered_model` and in
DEVIATIONS.md.

## 2. Population where the notification rate is not printed (sections 1, 3, 5)

Population = notifications ÷ rate × 100 000 in the same year (section 1). Where the rate or count is not printed:
the GBD population when the State is a whole GBD unit (Jammu and Kashmir with Ladakh); otherwise the value from the
nearest year with both (Lakshadweep, 2022). The source of each value is written to the outputs.
