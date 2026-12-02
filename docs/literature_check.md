# Literature and survey inputs: verification record (TPT plan Task 4)

Checked 2 Dec 2026. Abstracts were read through the Europe PMC REST API (`resultType=core`) and DOIs confirmed on
Crossref; the NTPS values were read in the pinned report PDF (`data/raw_manifest.csv`, `ntps_report`); the UN target
was read in the official document. Verbatim fragments are in `data/external/literature_inputs.csv`
(`quote_or_table`). Nothing here is from memory.

| Key | Value (range) | How it was obtained |
| --- | --- | --- |
| contact_prev_bact | 2.3% (1.2–3.2) | Bacteriologically confirmed TB among contacts screened in low- and middle-income settings: Morrison 2008 (2.3%), range from the lowest (Fox 2013, 1.2%) and highest (Velen 2021, 3.2%) pooled systematic-review estimates. No Indian pooled estimate was found. |
| ntps_prev_national | 316 (290–342) per 100 000 | NTPS 2019–21, age ≥15, microbiologically confirmed pulmonary TB (PDF p. 14). |
| contact_prev_ratio | 7.28 (3.51–11.03) | Derived: contact_prev_bact ÷ ntps_prev_national; bounds pair the low (high) contact prevalence with the high (low) NTPS bound. No source reports the ratio directly. |
| ntps_symptom_share | 0.574 (0.543–0.605) | 1 − 0.426: "42.6 % of the TB cases in the survey would have been missed if chest X-ray was not included" (PDF p. 111). Interval: binomial, n = 981 survey cases (computed here). It is the share a screen without chest X-ray (symptoms, past or current TB treatment) would reach. |
| prog_u5_2y | 1.29% (0.76–3.04) | Derived. Martinez 2020: 2-year cumulative TB risk 7.6% among all children <5 not on preventive therapy, counting prevalent cases; 83% of cases were diagnosed within 90 days (abstract, infected children). Risk after TB is ruled out = 7.6% × 0.17; the range uses 0.10–0.40 for the share of cases after day 90 (assumption, stated). |
| prog_5p_2y | 2.4% (1.6–3.8) | Derived. Paradkar 2020 (Pune and Chennai household contacts): incident TB 12 (8–19) per 1000 person-years × 2 years. All ages; most contacts ≥5 years received no preventive therapy then. Consistent with Velen 2021 (first-year incidence 2.0%). |
| tpt_rr | 0.40 (0.31–0.52) | Cochrane review of isoniazid (Smieja 2000); Martinez 2020 child contacts aHR 0.37 (0.30–0.47) agrees; 3HP non-inferior (Sterling 2011). |
| tpt_completion | 0.84 (0.41–0.97) | India Global Fund project, 208 districts in 23 States (Kalottee 2026, 84%); low: Maharashtra programme with unrecorded outcomes counted as not completed (Mundra 2026, 41%); high: 1HP trial completion (Swindells 2019, 97%). |
| target_initiation | 0.90 | UN General Assembly A/RES/78/5 (2023), para 48(b): at least 90% of people at high risk given preventive treatment by 2027, including about 30 million household contacts. |

Unresolved and not used: the under-5 infection prevalence among contacts (Martinez 2020 supplementary figure, not
read); PHOENIx trial results (not indexed).

Consistency note for the yield calibration: the expected yield uses bacteriologically confirmed prevalence, while the
programme's "diagnosed with TB" counts all forms. The comparison therefore favours the programme (observed is at
least as inclusive as expected), so an observed/expected ratio below 1 understates the gap rather than overstating it.
