"""D3 pre-registered ecological test (ANALYSIS_PLAN section 8).

Primary: across States, dy = a + b dx + e (OLS, unweighted), dx = change in under-5 TPT coverage 2021 -> 2022,
dy = change in the child (0-14) share of notifications 2022 -> 2023; 95% interval for b from a wild bootstrap
(Rademacher weights, percentile). Negative control: dy = change in the adult notification rate per 100 000.
Secondary: pooled cross-section y_{s,t+1} on x_{s,t} with a year effect, State-clustered wild bootstrap; and the
primary weighted by notifications. interpret() applies the reading rule fixed in the plan before the data were joined.
"""
from __future__ import annotations

import numpy as np

from tbtpt import units
from tbtpt.averted import SEED


def _num(s) -> float | None:
    return float(s) if s not in ("", None) else None


def outcomes(notif: dict[str, dict], paed: dict[str, dict]) -> dict[str, dict]:
    """unit -> child share of notifications and adult notification rate per 100 000, for one year.

    notif rows carry notif_total and rate_total (population = notif_total / rate_total x 1e5); paed rows carry
    child_total. Adult = total - child. India and units without total or child counts are left out; the adult rate is
    None where no rate is printed (the child share does not need one).
    """
    out = {}
    for u, n in notif.items():
        tot, rate = _num(n.get("notif_total")), _num(n.get("rate_total"))
        ch = _num((paed.get(u) or {}).get("child_total"))
        if u == units.NATIONAL or not tot or ch is None:
            continue
        out[u] = {"child_share": ch / tot, "adult_rate": (tot - ch) / (tot / rate * 1e5) * 1e5 if rate else None}
    return out


def _fit(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    sw = np.sqrt(w)
    return np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]


def _wild(X, y, w, clusters, n_boot, seed, col):
    beta = _fit(X, y, w)
    fitted, resid = X @ beta, y - X @ beta
    rng = np.random.default_rng(seed)
    ids, inv = np.unique(clusters, return_inverse=True)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        v = rng.choice((-1.0, 1.0), len(ids))[inv]
        boot[b] = _fit(X, fitted + resid * v, w)[col]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return beta, float(lo), float(hi)


def first_difference(dx: dict[str, float], dy: dict[str, float], n_boot: int = 9999, seed: int = SEED,
                     weights: dict[str, float] | None = None) -> dict:
    """Slope of dy on dx across units present in both, with a Rademacher wild-bootstrap 95% percentile interval."""
    us = sorted(set(dx) & set(dy) & (set(weights) if weights else set(dx)))
    x = np.array([dx[u] for u in us])
    y = np.array([dy[u] for u in us])
    w = np.array([weights[u] for u in us], float) if weights else np.ones(len(us))
    X = np.column_stack([np.ones(len(us)), x])
    beta, lo, hi = _wild(X, y, w, np.arange(len(us)), n_boot, seed, 1)
    return {"slope": float(beta[1]), "intercept": float(beta[0]), "lo": lo, "hi": hi, "n": len(us)}


def pooled_cross_section(x: dict[tuple, float], y: dict[tuple, float], years: tuple[int, ...] = (2021, 2022),
                         n_boot: int = 9999, seed: int = SEED) -> dict:
    """y[(unit, t+1)] on x[(unit, t)] for t in years with year effects (first year reference); clustered by State."""
    keys = sorted((u, t) for (u, t) in x if t in years and (u, t + 1) in y)
    xs = np.array([x[k] for k in keys])
    ys = np.array([y[(u, t + 1)] for u, t in keys])
    dummies = [np.array([1.0 if t == yr else 0.0 for _, t in keys]) for yr in years[1:]]
    X = np.column_stack([np.ones(len(keys)), xs, *dummies])
    beta, lo, hi = _wild(X, ys, np.ones(len(keys)), np.array([u for u, _ in keys]), n_boot, seed, 1)
    return {"slope": float(beta[1]), "lo": lo, "hi": hi, "n": len(keys), "clusters": len({u for u, _ in keys}),
            "year_effects": {yr: float(beta[2 + i]) for i, yr in enumerate(years[1:])}}


def interpret(primary: dict, negative: dict, expected: dict) -> dict:
    """Reading rule fixed in ANALYSIS_PLAN section 8 (intervals as {"lo", "hi"}; expected = D2 slope summary).

    i: interval contains 0 and the expected slope -> an effect of the size expected is not detectable;
    ii: excludes 0 and the negative control also excludes 0 with the same sign -> State-wide changes in case finding
        or recording; iii: excludes 0 and the negative control does not -> consistent with an effect, ecological;
    none: contains 0 but not the expected slope (a case the plan's rule does not name; reported as such).
    far_above_expected: the whole interval lies above the expected interval (read as confounding or recording).
    """
    lo, hi, e = primary["lo"], primary["hi"], expected["med"]
    has0 = lo <= 0 <= hi
    if has0 and lo <= e <= hi:
        rule, text = "i", "an effect of the size expected is not detectable with these data"
    elif not has0:
        same = (negative["lo"] > 0 and lo > 0) or (negative["hi"] < 0 and hi < 0)
        rule, text = ("ii", "association explained by State-wide changes in case finding or recording") if same \
            else ("iii", "consistent with an effect; ecological, not causal")
    else:
        rule, text = "none", "no association detected; the interval excludes the expected slope (rule not named)"
    return {"rule": rule, "text": text, "far_above_expected": bool(lo > expected["hi"])}
