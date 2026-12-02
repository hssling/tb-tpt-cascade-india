"""Q3 (ANALYSIS_PLAN section 5): does TPT reach the States with most TB?

Concentration index of an outcome (TPT starts per 100 000) across States ranked by burden (GBD TB incidence rate,
ascending), with population-weighted fractional ranks: C = 2 sum_i w_i (h_i - mu)(R_i - 1/2) / (W mu), where
R_i = (weight of States ranked below i + w_i / 2) / W and mu is the weighted mean. Positive C = the outcome is
concentrated where burden is higher. Ties in burden are broken by State name so that the result is deterministic.
"""
from __future__ import annotations

import numpy as np

from tbtpt.averted import SEED


def _ci(h: np.ndarray, r: np.ndarray, w: np.ndarray) -> float:
    order = np.lexsort((np.arange(len(r)), r))
    h, w = h[order], w[order]
    W = w.sum()
    R = (np.cumsum(w) - w / 2) / W
    mu = np.sum(w * h) / W
    return float(2 * np.sum(w * (h - mu) * (R - 0.5)) / (W * mu))


def _arrays(outcome: dict, rank_var: dict, weights: dict):
    us = sorted(u for u in outcome if u in rank_var and u in weights and outcome[u] is not None)
    return (us, np.array([outcome[u] for u in us], float), np.array([rank_var[u] for u in us], float),
            np.array([weights[u] for u in us], float))


def concentration_index(outcome: dict, rank_var: dict, weights: dict) -> float:
    """Concentration index of `outcome` over units ranked by `rank_var` (ascending), weighted by `weights`."""
    _, h, r, w = _arrays(outcome, rank_var, weights)
    return _ci(h, r, w)


def concentration_with_ci(outcome: dict, rank_var: dict, weights: dict, n_boot: int = 9999,
                          seed: int = SEED) -> dict:
    """Index with a 95% percentile interval from resampling States with replacement."""
    us, h, r, w = _arrays(outcome, rank_var, weights)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, len(us), len(us))
        boot[b] = _ci(h[i], r[i], w[i])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"ci": _ci(h, r, w), "lo": float(lo), "hi": float(hi), "n": len(us)}
