"""Averted burden (ANALYSIS_PLAN section 3) and the expected size of an effect (D2, section 7).

Extra starts at age a = max(0, target - m4_a) x eligible_a, a in {u5, 5p}; TB cases averted over two years =
sum_a extra starts_a x prog_a_2y x (1 - tpt_rr) x tpt_completion; deaths averted = cases x CFR of the State's GBD unit.
Uncertainty: posterior draws of m4 resampled with replacement to n and paired with independent draws of the literature
inputs, which are shared across States within one call so that totals are coherent. Literature inputs are centred on
their value (median for lognormal, mean for beta) with the spread fitted by least squares to the 95% bounds.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import optimize, stats

from tbtpt import literature, units

SEED = 20261202
AGES = ("u5", "5p")
PROG = {"u5": "prog_u5_2y", "5p": "prog_5p_2y"}
TOTAL = "All States"
Z = stats.norm.ppf(0.975)


def _beta_ab(m: float, lo: float, hi: float) -> tuple[float, float]:
    def loss(logk):
        k = math.exp(logk)
        q = stats.beta.ppf([0.025, 0.975], m * k, (1 - m) * k)
        return (q[0] - lo) ** 2 + (q[1] - hi) ** 2
    k = math.exp(optimize.minimize_scalar(loss, bounds=(0.0, 12.0), method="bounded", options={"xatol": 1e-9}).x)
    return m * k, (1 - m) * k


def draws_for(key: str, n: int, rng: np.random.Generator) -> np.ndarray:
    """n draws of a literature input: lognormal (median = value), beta (mean = value) or fixed."""
    r = literature.get(key)
    v, lo, hi, d = r["value"], r["low"], r["high"], r["distribution"]
    if d == "fixed":
        return np.full(n, v)
    if d == "lognormal":
        return np.exp(rng.normal(math.log(v), (math.log(hi) - math.log(lo)) / (2 * Z), n))
    if d == "beta":
        return rng.beta(*_beta_ab(v, lo, hi), n)
    raise ValueError(f"{key}: unknown distribution {d!r}")


class Joint:
    """Resampled posterior draws with one index vector per fit, shared by every State in a call, so that sums over
    States keep the joint posterior (draws of one fit are joint across States)."""

    def __init__(self, rng: np.random.Generator, n: int):
        self.rng, self.n, self.idx = rng, n, {}

    def __call__(self, fit_key: str, draws) -> np.ndarray:
        d = np.asarray(draws)
        k = (fit_key, len(d))
        if k not in self.idx:
            self.idx[k] = self.rng.integers(0, len(d), self.n)
        return d[self.idx[k]]


def cases_averted(extra, prog, rr, completion):
    return extra * prog * (1 - rr) * completion


def extra_starts(m4, eligible, target):
    return np.maximum(0.0, target - m4) * eligible


def _summ(x, point: float | None = None) -> dict:
    lo, med, hi = np.percentile(x, [2.5, 50, 97.5])
    out = {"lo": float(lo), "med": float(med), "hi": float(hi)}
    if point is not None:
        out["point"] = float(point)
    return out


def _counts(rows: list[dict], year: int) -> dict[str, dict[str, dict]]:
    """unit -> age -> {eligible, initiated} (None when missing)."""
    out: dict[str, dict[str, dict]] = {}
    for r in rows:
        if r["year"] == year and r["age"] in AGES and r["measure"] in ("eligible", "initiated"):
            out.setdefault(r["unit"], {}).setdefault(r["age"], {})[r["measure"]] = r["value"]
    return out


def _lit(n: int, rng: np.random.Generator, override: dict | None = None) -> dict[str, np.ndarray]:
    """Literature draws; `override` fixes named inputs at a constant (sensitivity S4). Draws are always taken so
    that the random stream does not depend on the override."""
    out = {k: draws_for(k, n, rng) for k in ("prog_u5_2y", "prog_5p_2y", "tpt_rr", "tpt_completion",
                                             "target_initiation")}
    for k, v in (override or {}).items():
        if k not in out:
            raise KeyError(f"override of unknown input {k!r}")
        out[k] = np.full(n, float(v))
    return out


def by_state(m_draws: dict[str, dict], rows: list[dict], year: int, n: int = 10_000, seed: int = SEED,
             burden: dict | None = None, override: dict | None = None) -> dict[str, dict]:
    """unit -> extra starts, cases and deaths averted (2.5/50/97.5%) if initiation reached the target at each age.

    m_draws: {age: {(unit, year): posterior draws of m4}}. Ages without eligible counts or draws are left out and
    listed under "ages". burden: {unit: {"cfr": ...}} from state_burden(); deaths are None without it.
    """
    rng = np.random.default_rng(seed)
    lit = _lit(n, rng, override)
    counts = _counts(rows, year)
    pick = Joint(rng, n)
    units_ = sorted({u for a in AGES for (u, y) in m_draws.get(a, {}) if y == year})
    out, tot_starts, tot_cases, tot_deaths = {}, np.zeros(n), np.zeros(n), np.zeros(n)
    for u in units_:
        starts, cases, ages = np.zeros(n), np.zeros(n), []
        for a in AGES:
            e = counts.get(u, {}).get(a, {}).get("eligible")
            d = m_draws.get(a, {}).get((u, year))
            if e is None or d is None:
                continue
            ex = extra_starts(pick(a, d), e, lit["target_initiation"])
            starts += ex
            cases += cases_averted(ex, lit[PROG[a]], lit["tpt_rr"], lit["tpt_completion"])
            ages.append(a)
        if not ages:
            continue
        cfr = (burden or {}).get(u, {}).get("cfr")
        deaths = cases * cfr if cfr is not None else None
        out[u] = {"extra_starts": _summ(starts), "cases": _summ(cases),
                  "deaths": _summ(deaths) if deaths is not None else None, "ages": ages}
        if u != units.NATIONAL:
            tot_starts += starts
            tot_cases += cases
            tot_deaths += deaths if deaths is not None else 0.0
    if out:
        out[TOTAL] = {"extra_starts": _summ(tot_starts), "cases": _summ(tot_cases),
                      "deaths": _summ(tot_deaths) if burden else None, "ages": list(AGES)}
    return out


def _value(rows: list[dict], year: int, age: str, measure: str):
    return next((r["value"] for r in rows if r["year"] == year and r["age"] == age and r["measure"] == measure), None)


def benchmark_scenario(step_draws: dict[str, dict], m4_draws: dict[str, dict], rows: list[dict], year: int,
                       bench: dict[str, float], n: int = 10_000, seed: int = SEED, burden: dict | None = None,
                       override: dict | None = None) -> dict[str, dict]:
    """Secondary scenario: all four steps at benchmark (steps already above it are kept).

    Extra eligible = notified x prod_k max(m_k, bench_k) - notified x prod_k m_k (k = m1..m3, posterior draws),
    split by age by the State's under-5 share of listed contacts; starts at benchmark at age a =
    (eligible_a + share_a x extra eligible) x max(m4_a, bench m4); extra starts = that - eligible_a x m4_a.
    """
    rng = np.random.default_rng(seed)
    lit = _lit(n, rng, override)
    counts = _counts(rows, year)
    pick = Joint(rng, n)
    out, tot = {}, {"extra_starts": np.zeros(n), "cases": np.zeros(n), "deaths": np.zeros(n)}
    all_cfr = True
    for u in sorted({u for (u, y) in step_draws["m1"] if y == year}):
        if u == units.NATIONAL:
            continue
        ur = [r for r in rows if r["unit"] == u]
        notified, hu5, hall = (_value(ur, year, "index", "notified_pbct"), _value(ur, year, "u5", "hhc"),
                               _value(ur, year, "all", "hhc"))
        d = [step_draws[k].get((u, year)) for k in ("m1", "m2", "m3")] +             [m4_draws[a].get((u, year)) for a in AGES]
        el = [counts.get(u, {}).get(a, {}).get("eligible") for a in AGES]
        if not notified or hu5 is None or not hall or any(x is None for x in d + el):
            continue
        m1, m2, m3, m4u, m4p = (pick(k, x) for k, x in zip(("m1", "m2", "m3", "u5", "5p"), d))
        now = notified * m1 * m2 * m3
        best = notified * np.maximum(m1, bench["m1"]) * np.maximum(m2, bench["m2"]) * np.maximum(m3, bench["m3"])
        extra_el = np.maximum(0.0, best - now)
        share = {"u5": hu5 / hall, "5p": 1 - hu5 / hall}
        starts, cases = np.zeros(n), np.zeros(n)
        for a, e, m4 in zip(AGES, el, (m4u, m4p)):
            ex = (e + share[a] * extra_el) * np.maximum(m4, bench["m4"]) - e * m4
            starts += ex
            cases += cases_averted(ex, lit[PROG[a]], lit["tpt_rr"], lit["tpt_completion"])
        cfr = (burden or {}).get(u, {}).get("cfr")
        out[u] = {"extra_starts": _summ(starts), "cases": _summ(cases),
                  "deaths": _summ(cases * cfr) if cfr is not None else None}
        tot["extra_starts"] += starts
        tot["cases"] += cases
        if cfr is None:
            all_cfr = False
        else:
            tot["deaths"] += cases * cfr
    if out:
        out[TOTAL] = {"extra_starts": _summ(tot["extra_starts"]), "cases": _summ(tot["cases"]),
                      "deaths": _summ(tot["deaths"]) if all_cfr else None}
    return out


def populations(notif: dict[int, list[dict]], gbd_pop: dict) -> tuple[dict, dict]:
    """{year: {State: population}} and {year: {State: source}}; India left out.

    Population = notifications / rate x 1e5 in the same year; else GBD population when the State is a whole GBD unit
    (gbd_pop as from gbd.population(): {(unit, year, "Both", "All ages"): people}); else notifications / rate from
    the nearest year with both (earlier year on a tie).
    """
    def nr(r):
        try:
            n, rt = float(r["notif_total"]), float(r["rate_total"])
        except (TypeError, ValueError):
            return None
        return n / rt * 1e5 if rt else None

    direct = {y: {r["state"]: nr(r) for r in rs if r["state"] != units.NATIONAL} for y, rs in notif.items()}
    members: dict[str, int] = {}
    for s in {s for d in direct.values() for s in d}:
        members[units.to_gbd(s)] = members.get(units.to_gbd(s), 0) + 1
    pop, src = {}, {}
    for y, d in direct.items():
        pop[y], src[y] = {}, {}
        for s, v in sorted(d.items()):
            g = units.to_gbd(s)
            if v is not None:
                pop[y][s], src[y][s] = v, "notifications/rate"
            elif members[g] == 1 and (g, y, "Both", "All ages") in gbd_pop:
                pop[y][s], src[y][s] = gbd_pop[(g, y, "Both", "All ages")], "GBD"
            else:
                near = sorted((abs(yy - y), yy) for yy in direct if direct[yy].get(s) is not None)
                if not near:
                    raise KeyError(f"no population for {s} in any year")
                pop[y][s], src[y][s] = direct[near[0][1]][s], f"nearest year {near[0][1]}"
    return pop, src


def state_burden(incidence: dict, deaths: dict, population: dict[str, float], year: int) -> dict[str, dict]:
    """State -> GBD incidence (apportioned by population share where States share a GBD unit), deaths and CFR.

    incidence, deaths: {(gbd unit, year): (val, lo, hi, flag)} as from gbd.total_tb(); population: {State: people}.
    """
    gunit = {s: units.to_gbd(s) for s in population}
    pool: dict[str, float] = {}
    for s, g in gunit.items():
        pool[g] = pool.get(g, 0.0) + population[s]
    out = {}
    for s, g in sorted(gunit.items()):
        if (g, year) not in incidence or (g, year) not in deaths:
            raise KeyError(f"GBD {year} incidence or deaths missing for {g} (State {s})")
        share = population[s] / pool[g]
        inc, dth = incidence[(g, year)][0], deaths[(g, year)][0]
        out[s] = {"gbd_unit": g, "pop_share": share, "incidence": inc * share, "deaths": dth * share,
                  "cfr": dth / inc}
    return out


def d2_share(rows: list[dict], year: int, burden: dict[str, dict], n: int = 10_000, seed: int = SEED) -> dict:
    """unit -> share of yearly GBD incidence averted by current starts and by starts at the target (2.5/50/97.5%)."""
    rng = np.random.default_rng(seed)
    lit = _lit(n, rng)
    cen = {k: literature.get(k)["value"] for k in lit}
    out = {}
    for u, ages in sorted(_counts(rows, year).items()):
        if u not in burden:
            continue
        cur, tgt, pc, pt, used = np.zeros(n), np.zeros(n), 0.0, 0.0, []
        for a in AGES:
            c = ages.get(a, {})
            e, i = c.get("eligible"), c.get("initiated")
            if e is None or i is None:
                continue
            eff = lit[PROG[a]] * (1 - lit["tpt_rr"]) * lit["tpt_completion"]
            ceff = cen[PROG[a]] * (1 - cen["tpt_rr"]) * cen["tpt_completion"]
            cur += i * eff
            tgt += np.maximum(i, lit["target_initiation"] * e) * eff
            pc += i * ceff
            pt += max(i, cen["target_initiation"] * e) * ceff
            used.append(a)
        if not used:
            continue
        den = 2 * burden[u]["incidence"]
        out[u] = {"share_current": _summ(cur / den, pc / den), "share_target": _summ(tgt / den, pt / den),
                  "ages": used}
    return out


def expected_slope(rows: list[dict], notif_next: float, exposure_year: int = 2022, n: int = 10_000,
                   seed: int = SEED) -> dict:
    """Change in the child share of notifications per 1.0 change in under-5 coverage if every averted case were a
    notified child: national u5 eligible x prog_u5_2y / 2 x (1 - tpt_rr) x tpt_completion / notifications next year."""
    e = _counts(rows, exposure_year).get(units.NATIONAL, {}).get("u5", {}).get("eligible")
    if e is None:
        raise KeyError(f"national under-5 eligible contacts missing for {exposure_year}")
    rng = np.random.default_rng(seed)
    lit = _lit(n, rng)
    cen = {k: literature.get(k)["value"] for k in lit}
    f = lambda d: e * d["prog_u5_2y"] / 2 * (1 - d["tpt_rr"]) * d["tpt_completion"] / notif_next  # noqa: E731
    return _summ(f(lit), f(cen))
