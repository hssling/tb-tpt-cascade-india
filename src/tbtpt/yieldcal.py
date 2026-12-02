"""Q2 yield calibration (ANALYSIS_PLAN section 4): is household-contact screening finding the TB it should?

P_s = NTPS 2019-21 prevalence (age >= 15, per 100 000) of the State's NTPS unit (a group unit applies to each member
State), lognormal from its CI; States outside every NTPS unit get NTPS national x (GBD incidence rate of the mapped
unit / India's, same year), labelled "model-scaled".
E1 = contact_prev_ratio x P_s (evidence expectation); E2 = E1 x ntps_symptom_share (what a screen without chest X-ray
could reach); observed = posterior yield (diagnosed / screened).
Reported: O/E2; algorithm ceiling = (E1 - E2) x screened; under-detection = (E2 - observed) x screened.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from tbtpt import external, literature, units
from tbtpt.averted import SEED, Z, Joint, _summ, draws_for

NTPS, SCALED = "NTPS", "model-scaled"


@lru_cache(maxsize=1)
def _ntps() -> dict[str, tuple[float, float, float]]:
    out = {}
    for r in external.load("ntps_units"):
        for m in r["member_states"].split(";"):
            c = units.canon(m)
            if c is None:
                raise KeyError(f"NTPS member {m!r} has no canonical State name")
            out[c] = (float(r["prevalence"]), float(r["ci_low"]), float(r["ci_high"]))
    return out


def state_prevalence(unit: str, inc_rate: dict | None = None, year: int | None = None
                     ) -> tuple[float, float, float, str]:
    """(value, lo, hi, label) per 100 000. inc_rate: {(GBD unit, year): incidence rate}, needed for model-scaled."""
    if unit in _ntps():
        return (*_ntps()[unit], NTPS)
    g = units.to_gbd(unit)
    if not inc_rate or (g, year) not in inc_rate or (units.NATIONAL, year) not in inc_rate:
        raise KeyError(f"{unit}: not in NTPS and no GBD incidence rate for {g} / India in {year}")
    k = inc_rate[(g, year)] / inc_rate[(units.NATIONAL, year)]
    nat = literature.get("ntps_prev_national")
    return nat["value"] * k, nat["low"] * k, nat["high"] * k, SCALED


def _prevalence_draws(cache: dict, rng, n: int, val: float, lo: float, hi: float, label: str) -> np.ndarray:
    """Per-person prevalence draws. One set per NTPS unit (its members share one estimate); model-scaled States share
    one set of national draws, each scaled by its GBD incidence ratio."""
    nat = literature.get("ntps_prev_national")
    key = ("national",) if label == SCALED else (val, lo, hi)
    if key not in cache:
        v, l_, h = (nat["value"], nat["low"], nat["high"]) if label == SCALED else (val, lo, hi)
        cache[key] = np.exp(rng.normal(math.log(v), (math.log(h) - math.log(l_)) / (2 * Z), n))
    scale = val / nat["value"] if label == SCALED else 1.0
    return cache[key] * scale / 1e5


def ceiling(e1, e2, screened):
    return (e1 - e2) * screened


def under_detection(e2, observed, screened):
    return (e2 - observed) * screened


def layers(rows: list[dict], year: int, yield_draws: dict, n: int = 10_000, seed: int = SEED,
           inc_rate: dict | None = None, keep_draws: bool = False) -> dict[str, dict]:
    """unit -> E1, E2, observed, o_e2, ceiling, under_detection (2.5/50/97.5%), label, screened, diagnosed.

    yield_draws: {(unit, year): posterior draws of diagnosed / screened}. Units without screened/diagnosed counts or
    draws are left out. The India row is left out (its prevalence is the national survey value, not a State's).
    """
    rng = np.random.default_rng(seed)
    ratio = draws_for("contact_prev_ratio", n, rng)
    share = draws_for("ntps_symptom_share", n, rng)
    v: dict[str, dict] = {}
    for r in rows:
        if r["year"] == year and r["age"] == "all" and r["measure"] in ("screened", "diagnosed"):
            v.setdefault(r["unit"], {})[r["measure"]] = r["value"]
    out, cache, pick = {}, {}, Joint(rng, n)
    for u in sorted(v):
        s, dx, yd = v[u].get("screened"), v[u].get("diagnosed"), yield_draws.get((u, year))
        if u == units.NATIONAL or not s or dx is None or yd is None:
            continue
        val, lo, hi, label = state_prevalence(u, inc_rate, year)
        p = _prevalence_draws(cache, rng, n, val, lo, hi, label)
        e1 = ratio * p
        e2 = e1 * share
        obs = pick("yield", yd)
        out[u] = {"label": label, "screened": s, "diagnosed": dx, "E1": _summ(e1), "E2": _summ(e2),
                  "observed": _summ(obs), "o_e2": _summ(obs / e2), "ceiling": _summ(ceiling(e1, e2, s)),
                  "under_detection": _summ(under_detection(e2, obs, s))}
        if keep_draws:
            out[u]["_draws"] = {"E1": e1, "E2": e2, "observed": obs}
    return out
