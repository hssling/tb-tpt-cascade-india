# Deviations from the analysis plan

The analysis plan (ANALYSIS_PLAN.md, v1.0) was approved by the author on 2 Dec 2026 and fingerprinted in
ANALYSIS_PLAN.sha256 before any estimate was computed. Every departure from it is listed here with the results
before and after.

## Amendment 1 (ANALYSIS_PLAN_AMENDMENT_1.md, fingerprinted in ANALYSIS_PLAN_AMENDMENT_1.sha256)

### 1. State-year deviation in the cascade models

Reason: the original model (plan v1.0) failed its own posterior predictive check (section 3), because States moved in
different directions between 2022 and 2023 and one common year effect cannot represent that. Written and
fingerprinted after a code-check run and before any averted-burden, yield, equity or D3 estimate was produced.

| Production run (4 × 1000 × 1000) | Original model (plan v1.0) | Amended model (primary) |
| --- | --- | --- |
| Share of observed counts inside 95% predictive intervals, by step | m1 0.43, m2 0.59, m3 0.34, m4 0.21, screen 0.31, yield 0.66, m4 <5 0.27, m4 ≥5 0.14 | 1.00 for every step |
| Convergence (max R-hat, min ESS) | 1.0007, 2151 | 1.0020, 1419 |
| TB cases averted over 2 years if initiation reached 90%, 2023 (median, 95% interval) | 26 327 (11 388–44 200) | 26 328 (11 393–44 195) |
| Observed ÷ algorithm-adjusted expected yield (O/E2), 2023 | 0.241 (0.135–0.435) | 0.240 (0.134–0.437) |
| States whose most probable binding step is initiation (m4), 2023 | 34 of 35 | 34 of 35 |

The headline results do not depend on the amendment. Under the amended model, a predictive check that every State-year passes is expected and is not by
itself evidence of fit; its purpose here is to show that the original form could not reproduce the data.

Implementation note: the State effect is integrated out (each State's vector of cell values is multivariate normal
with covariance σ²J + τ²I). This is the same model; the centred and non-centred forms of the State effect mixed too
slowly to meet the convergence rule.

### 2. Population where the notification rate is not printed

Jammu and Kashmir (with Ladakh), all years: no rate printed → GBD population of the same unit. Lakshadweep, 2021 and
2023: no count printed → value for 2022. Affects TPT starts per 100 000 (Q3) and GBD apportioning for these two
units only. Sources are listed in `outputs/results.json` (`population_sources`).

## Clarifications (no change to any rule)

- Wording (v1.0.1): "pre-registered" in ANALYSIS_PLAN.md and "registered model" in ANALYSIS_PLAN_AMENDMENT_1.md
  mean fixed by SHA-256 fingerprint before analysis; the plan was not lodged with an external registry. Both
  files are fingerprinted and are left unchanged; elsewhere the terms are "pre-specified" and "original model".
  The key `registered_model` in `outputs/results.json` holds the original-model results.

- S1 (flagged State-years dropped): the models behind the averted-burden and yield results (initiation by age,
  yield) are refitted; the observed binding step and D3 are recomputed. The visit, listing and eligibility models
  are not refitted for S1.
- The D3 reading rule (section 8) names three cases. A fourth (interval containing 0 but excluding the expected
  slope) would have been reported as "rule not named"; it did not occur (result: case i).
- "A b far larger than the D2 expectation" is operationalised as the whole interval lying above the expected
  interval.
- D3 sample: the child share needs only notification and child counts, so Jammu and Kashmir (no printed rate) is in
  the primary test, giving the n = 34 fixed with the minimum detectable effect. It is left out of the negative control,
  which needs a printed rate (n = 33). An earlier run had dropped it from both.
- Uncertainty is propagated jointly: posterior draws are resampled with one index set per model, shared by all States,
  so national totals keep the joint posterior; NTPS group members share one set of prevalence draws, and
  model-scaled States share the national draws.
- Literature inputs: lognormal inputs have their median at the stated value and binomial-type (beta) inputs their mean;
  the spread is fitted by least squares to the 95% bounds. Asymmetric bounds cannot be met exactly (prog_u5_2y upper
  bound 0.026 against 0.0304), which is why S4 also runs prog_u5_2y fixed at 0.0304.
- Convergence: R-hat and effective sample size are numpyro's split-chain R-hat and effective sample size, not the
  rank-normalised R-hat and bulk ESS named in section 3; the worst values (R-hat 1.002, ESS 1 419) clear the rule
  with a wide margin.
- Software: numpyro's random draws depend on JAX, which the plan's software list omits; jax and jaxlib 0.8.1 are used
  and pinned.
