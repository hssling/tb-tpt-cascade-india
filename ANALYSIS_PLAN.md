# Analysis plan: household-contact TB preventive treatment across India's States, 2021–2023

Version 1.0, written 2 Dec 2026, before any cascade, model, yield, averted-burden, equity or panel estimate was
computed. After the author approves it, its SHA-256 (line endings normalised to LF) is stored in
ANALYSIS_PLAN.sha256 and `src/run_all.py` refuses to run if the file changes. Any later change is a numbered
amendment, fixed the same way before it is run; every departure is listed in DEVIATIONS.md with results before
and after.

What was computed before this plan: the extraction of the published tables and their quality flags
(`data/extracted/`), the literature inputs (`data/external/literature_inputs.csv`), and the minimum detectable
effect for D3 from the exposure and outcome marginals taken separately (`docs/mde.json`). Descriptive national
totals were read to write this plan (e.g. 2023: 3 603 504 contacts eligible, 1 027 471 started TPT).

## 1. Data and units

- **Cascade:** India TB Report annex tables 7.1–7.4 (`docs/itr_table_map.md`) for data years 2021, 2022, 2023;
  35 States/UTs plus India. Jammu and Kashmir and Ladakh are one unit (summed when both rows are complete).
  2021: contacts ≥5 years cover July–December only; the 2021 all-ages table mixes a full year of <5 contacts with
  half a year of ≥5 contacts. 2021 is used only for the under-5 cascade and as description; it is never annualised.
- **Proportions are recomputed from counts;** printed percentages are used only as checks.
- **Burden:** NTPS 2019–21 Table 20 (20 units; a group unit's estimate applies to each member State); GBD 2023 TB
  incidence and deaths (TB plus the three HIV/AIDS–TB causes), all ages, both sexes, by GBD unit and year. ITR
  States sharing a GBD unit ("Other Union Territories") receive the unit's rates, and counts apportioned by
  population share.
- **Population and notifications by State-year:** pinned India TB Report notification tables
  (`notif_*`, `paed_*`; population = notified / rate × 100 000).

## 2. Data-quality rules (implemented in `src/tbtpt/quality.py`)

1. A count larger than its denominator is impossible and set to missing (`impossible`; 5 cells, all "treated").
2. "NA", "---" or a spreadsheet error is missing (`na`); a missing value whose upstream count is 0 (e.g. treated
   when none were diagnosed) is recorded as `na_structural`.
3. A printed percentage disagreeing with the counts by more than 1 point is kept and flagged; where this affects
   at least half of ≥5 States in one column it is recorded once as `column_pct_pattern` (found: the all-contacts
   "screened" column in 2022 and 2023).
4. **Primary analysis:** all cells after rules 1–2. **Sensitivity S1:** drop every State-year with any flag other
   than `na_structural` and `column_pct_pattern` (24 State-years, mostly small States and UTs). *For approval:
   this refines the design's "drop every State-year with any flag", which would have removed nearly all 2022 and
   2023 State-years because of a printing pattern and structural blanks rather than cell errors.*

## 3. Q1 — where contacts are lost, and what closing the gaps buys

**End-to-end metric** (all ages, 2022 and 2023): TPT starts per notified PBCT index patient = m1 × m2 × m3 × m4,
an exact identity:
- m1 = visited / notified_pbct (index patients visited);
- m2 = hhc_all / visited (contacts listed per visited index patient);
- m3 = eligible / hhc_all (contacts eligible for TPT);
- m4 = initiated / eligible (eligible contacts started on TPT).

Quality steps reported outside the product: screen = screened / hhc_all; yield = diagnosed / screened.

**Model** (numpyro, NUTS, 4 chains × 1000 warm-up × 1000 draws, seed 20261202), fitted to 2022–2023 State-years
(India row excluded):
- binomial steps k ∈ {m1, m3, m4, screen, yield}: y ~ Binomial(n, p); logit p = α_k + u_{k,s} + β_{k,t};
  u_{k,s} ~ Normal(0, σ_k); σ_k ~ HalfNormal(1); α_k ~ Normal(0, 2.5); β_{k,2023} ~ Normal(0, 1), 2022 reference;
- m2: hhc_all ~ Poisson(visited × λ); log λ = α + u_s + β_t with the same priors;
- an under-5 model of m4 (initiated / eligible, contacts <5) over 2021–2023 with the same form, and a ≥5 model of
  m4 over 2022–2023, used for the averted-burden split by age;
- missing cells are left out of the likelihood; the State still receives a pooled posterior.
Convergence: max R-hat ≤ 1.01 and min bulk ESS ≥ 400, else the run stops. Posterior predictive check: share of
observed counts inside 95% predictive intervals, by step, reported.

**Benchmarks:** m4 → 0.90 (UN 2023 target, `target_initiation`); m1, m2, m3 → the 75th percentile of the observed
State values in the same year (S2 sensitivity: m4 also at its 75th percentile).

**Binding step** of a State-year: the step with the largest ratio benchmark / m among steps below benchmark; its
posterior probability is the share of draws in which it is the binding step. **Decomposition:** log(metric_s) −
log(metric_benchmark) = Σ_k [log m_k,s − log benchmark_k], reported per step (exact).

**Averted burden** (per State, 2023; 2022 as secondary), primary scenario = initiation reaches 90% at each age:
- extra starts_a = max(0, 0.90 − m4_a) × eligible_a, a ∈ {<5, ≥5};
- TB cases averted over 2 years = Σ_a extra starts_a × prog_a_2y × (1 − tpt_rr) × tpt_completion;
- deaths averted = cases averted × CFR of the mapped GBD unit in the same year (GBD deaths / incidence);
- secondary scenario: all four steps at benchmark (extra eligible contacts split by the State's <5 share of
  listed contacts);
- uncertainty: posterior draws of m4 resampled with replacement to 10 000 and paired with independent draws of
  the literature inputs (lognormal for risks and ratios from value and 95% bounds; beta for proportions matched to
  value and bounds; `target_initiation` fixed); medians and 2.5/97.5 percentiles reported. Number needed to treat
  = extra starts / cases averted.

## 4. Q2 — is contact screening finding the TB it should?

Per State-year (2022, 2023), using screened contacts (all ages):
- P_s = NTPS prevalence of the State's NTPS unit (lognormal from its CI); for States without an NTPS unit, P_s =
  NTPS national × (GBD incidence rate of the mapped unit ÷ GBD incidence rate of India, same year), labelled
  "model-scaled";
- **E1** (evidence expectation) = contact_prev_ratio × P_s;
- **E2** (algorithm-adjusted) = E1 × ntps_symptom_share (what a screen without chest X-ray could reach);
- **observed** = posterior yield (diagnosed / screened);
- reported: O/E2, (E1 − E2) × screened ("algorithm ceiling": cases beyond a symptom screen's reach), (E2 −
  observed) × screened ("under-detection within the current algorithm"), each with 2.5/97.5 percentiles over
  10 000 draws.
Reading rule (stated in advance): expected values use bacteriologically confirmed prevalence while observed counts
all forms, so O/E2 < 1 understates the shortfall. NTPS prevalence is for age ≥15 while contacts include children.
**S3:** NTPS States only.

## 5. Q3 — does TPT reach the States with most TB?

Concentration index of TPT starts per 100 000 population (all ages, 2023; 2022 secondary) across States, ranked by
the mapped GBD TB incidence rate (ascending), population-weighted fractional rank; positive = TPT concentrated
where incidence is higher. 95% interval by State bootstrap (9 999, seed 20261202). Descriptive table of coverage
(m4) against burden.

## 6. D1 — what the evidence says about TPT's effect

Narrative synthesis of verified sources (`docs/d1_sources.md`): individual efficacy (isoniazid RR 0.40; child
contacts aHR 0.37; 3HP and 1HP non-inferior; levofloxacin for MDR-TB contacts, pooled 0.41) and population-level
evidence (community-wide isoniazid in gold mines: no durable effect, rate ratio 1.00 after treatment). No new
estimate.

## 7. D2 — how large an effect on burden to expect

- Share of State incidence averted (per year) by current TPT = [Σ_a starts_a × prog_a_2y × (1 − tpt_rr) ×
  tpt_completion] / (2 × GBD incidence of the State); and the same with starts at 90% initiation.
- **Expected D3 slope** = (national under-5 eligible contacts 2022 × prog_u5_2y / 2 × (1 − tpt_rr) ×
  tpt_completion) ÷ national notifications 2023: the change in the child share of notifications per 1.0 change in
  under-5 coverage, if every averted case were a notified child. Reported with its 95% interval.

## 8. D3 — pre-registered ecological test (always run and reported)

- **Primary:** across States, Δy = a + b·Δx + e, with Δx = under-5 TPT coverage 2022 − 2021 (initiated/eligible,
  contacts <5) and Δy = child (0–14) share of notifications 2023 − 2022. OLS, unweighted; 95% interval for b from a
  wild bootstrap (Rademacher weights, 9 999 replicates, seed 20261202, percentile interval).
- **Negative control:** the same with Δy = adult (total − child) notification rate per 100 000, 2023 − 2022.
- **Secondary:** pooled cross-section, y_{s,t+1} on x_{s,t} for t ∈ {2021, 2022} with a year effect, State-clustered
  wild bootstrap; and the primary weighted by notifications.
- **Minimum detectable effect** (`docs/mde.json`, fixed before joining): sd(Δx) = 0.1544 (35 States), sd(Δy) =
  0.00446 (34 States), n = 34 with both, α = 0.05, power 0.80 → **MDE of b = 0.0143**.
- **Interpretation (fixed now):** (i) if the 95% interval of b contains both 0 and the D2 expected slope, the
  result reads "an effect of the size expected is not detectable with these data"; (ii) if it excludes 0 and the
  negative-control interval also excludes 0 with the same sign, it reads "association explained by State-wide
  changes in case finding or recording"; (iii) if it excludes 0 and the negative control does not, it reads
  "consistent with an effect; ecological, not causal". A b far larger than the D2 expectation is read as
  confounding or recording change, not as TPT effect. The paper never states that TPT "does not work" or that it
  "breaks transmission" from this test.

## 9. Sensitivity analyses

S1 drop flagged State-years (section 2); S2 m4 benchmark at the 75th percentile instead of 0.90; S3 Q2 restricted
to NTPS States; S4 averted burden with prog_u5_2y at 7.6% × 0.40 (upper bound) and with prog_5p_2y at its bounds
(reported as ranges, already inside the Monte Carlo); S5 D3 excluding States with fewer than 1 000 notifications in
2022.

## 10. Outputs and reproducibility

`outputs/results.json` and CSVs (cascade, binding, decomposition, averted, d2, yield, equity, panel, flags
summary, diagnostics), figures at 600 dpi; seeds fixed; two full runs must give byte-identical outputs; a mutation
check (≥12 mutants) must be killed by the test suite. Software: Python 3.14, numpy 2.3.5, scipy 1.16.3, pandas
2.3.3, statsmodels 0.14.5, numpyro 0.19.0, PyMuPDF 1.27.2.3, matplotlib 3.10.7.
