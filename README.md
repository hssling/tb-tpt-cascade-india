# tbtpt: household-contact TB preventive treatment across India's States, 2021-2023

Code and derived data for a pre-specified analysis of the household-contact tuberculosis preventive treatment (TPT)
cascade in Indian States and Union Territories, data years 2021-2023. It asks:
- **Q1.** At which step are household contacts lost (index patient visited, contacts listed, assessed eligible,
  started on TPT), and how many TB cases and deaths would closing the gap avert?
- **Q2.** Does contact screening find as much TB as the evidence and the national prevalence survey lead one to
  expect?
- **Q3.** Is TPT concentrated in the States with most TB?
- **D1-D3.** What effect of TPT on burden can be expected (D1 evidence, D2 expected size), and is one visible across
  States (D3, a pre-specified ecological test with a negative control and a minimum detectable effect)?

## Contents

- `ANALYSIS_PLAN.md`: the analysis plan, fixed with a SHA-256 fingerprint (`ANALYSIS_PLAN.sha256`) after the tables
  were extracted and checked and before any estimate was computed. `ANALYSIS_PLAN_AMENDMENT_1.md` (fingerprinted the
  same way) adds a State-year term to the cascade models; `DEVIATIONS.md` gives results before and after.
- `docs/`: table map of the India TB Reports with check values (`itr_table_map.md`), verification of every
  literature input (`literature_check.md`) and of the evidence on TPT's effect (`d1_sources.md`), and the minimum
  detectable effect fixed before exposure and outcome were joined (`mde.json`).
- `src/tbtpt/`:
  - `extract.py` reads the annexure tables (index patients, contacts by age) and `quality.py` applies the flag rules.
  - `cascade.py` computes the four steps, benchmarks, binding step and exact log decomposition; `model.py` fits the
    hierarchical Bayesian models (numpyro, NUTS) and posterior binding-step probabilities.
  - `averted.py` (cases and deaths averted, expected effect size), `yieldcal.py` (screening yield against
    expectation), `equity.py` (concentration index), `panel.py` (D3 first-difference test and its reading rule).
  - `units.py`, `external.py`, `gbd.py`, `literature.py`, `mde.py`: unit names, pinned inputs with SHA-256 checks,
    GBD reader, literature inputs and the minimum detectable effect.
- `src/run_all.py` refuses to run if the plan or an amendment changed, then writes every reported number to
  `outputs/` (byte-identical on rerun); `src/figures.py` draws the figures (600 dpi).
- `tests/`: unit tests with check values from the printed pages and synthetic data with known answers;
  `verification/mutate.py` alters each rule and confirms a test fails.
- `data/raw_manifest.csv` and `data/gbd_manifest.csv` give the SHA-256 of the source files, which are not
  redistributed (`data_raw/` is not tracked): India TB Reports 2022-2024, the National TB Prevalence Survey report,
  and two GBD 2023 Results Tool downloads (query recorded in the manifest).

## Run

```
python -I -m pip install numpy==2.3.5 scipy==1.16.3 pandas==2.3.3 statsmodels==0.14.5 numpyro==0.19.0 jax==0.8.1 jaxlib==0.8.1 pymupdf==1.27.2.3 matplotlib==3.10.7 pytest
python -I -m pytest -q
python -I src/run_all.py            # full run, about 25 minutes on a desktop CPU
python -I src/run_all.py --fast     # code check with fewer draws; writes outputs_fast/
python -I verification/mutate.py
```

Seed 20261202 throughout. Python 3.14.

## Citation

Siddalingaiah HS. tbtpt: household-contact TB preventive treatment across India's States, 2021-2023. Code, extracted data and analysis plan. Version 1.0.1. Zenodo, 2026. https://doi.org/10.5281/zenodo.24744375 (all versions: https://doi.org/10.5281/zenodo.24743602)

## Licences

- Code: MIT (`LICENSE`).
- Derived data and outputs: CC BY-NC 4.0 (`LICENSE-DATA`).
