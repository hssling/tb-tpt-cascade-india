"""Hierarchical Bayesian cascade model (ANALYSIS_PLAN section 3), numpyro NUTS.

Binomial steps: y ~ Binomial(n, p), logit p = theta_unit + beta_year (first year is the reference);
theta ~ N(alpha, sigma) (i.e. alpha + u_unit with u ~ N(0, sigma)), alpha ~ N(0, 2.5), sigma ~ HalfNormal(1),
beta ~ N(0, 1). The centred form is used because the counts are large and the data dominate.
Count step (contacts per visited index patient): y ~ Poisson(offset * lambda), log lambda with the same structure.
Amendment 1 (cell_effect=True): a State-year deviation e_{s,t} ~ N(0, tau), tau ~ HalfNormal(1), is added to the
linear predictor, because State trajectories between years differ more than a common year effect allows (the
original form (plan v1.0) fails its posterior predictive check). Cells without data take e from N(0, tau). It is written in the
form with theta integrated out (same model): each State's vector of cell values mu_s ~ MVN(alpha + beta,
sigma^2 J + tau^2 I), where J is all ones. The counts pin each mu and no State-level parameter is left to mix.
Cells with a missing count are left out of the likelihood; every unit-year still gets a posterior through pooling.
Chains run sequentially so that a seed gives identical draws.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from numpyro.diagnostics import summary
from numpyro.infer import MCMC, NUTS

numpyro.enable_x64()

STEPS = ("m1", "m2", "m3", "m4")


def _index(data: list[dict], years: tuple[int, ...]):
    units = sorted({d["unit"] for d in data})
    ui = {u: i for i, u in enumerate(units)}
    yi = {y: i for i, y in enumerate(years)}
    return units, ui, yi


def _linear(n_units: int, n_years: int):
    alpha = numpyro.sample("alpha", dist.Normal(0.0, 2.5))
    sigma = numpyro.sample("sigma", dist.HalfNormal(1.0))
    theta = numpyro.sample("theta", dist.Normal(alpha, sigma).expand([n_units]))
    beta = numpyro.sample("beta", dist.Normal(0.0, 1.0).expand([n_years - 1])) if n_years > 1 else jnp.zeros(0)
    return theta, jnp.concatenate([jnp.zeros(1), beta])


def _cells(n_units, n_years, cell_effect):
    """Linear predictor for every (unit, year) cell."""
    if not cell_effect:
        theta, beta = _linear(n_units, n_years)
        return theta[:, None] + beta[None, :]
    alpha = numpyro.sample("alpha", dist.Normal(0.0, 2.5))
    sigma = numpyro.sample("sigma", dist.HalfNormal(1.0))
    beta = numpyro.sample("beta", dist.Normal(0.0, 1.0).expand([n_years - 1])) if n_years > 1 else jnp.zeros(0)
    tau = numpyro.sample("tau", dist.HalfNormal(1.0))
    cov = sigma ** 2 * jnp.ones((n_years, n_years)) + tau ** 2 * jnp.eye(n_years)
    loc = alpha + jnp.concatenate([jnp.zeros(1), beta])
    return numpyro.sample("mu", dist.MultivariateNormal(loc, covariance_matrix=cov).expand([n_units]))


def _binomial_model(u, t, n, y, n_units, n_years, cell_effect=False):
    numpyro.sample("y", dist.Binomial(total_count=n, logits=_cells(n_units, n_years, cell_effect)[u, t]), obs=y)


def _poisson_model(u, t, off, y, n_units, n_years, cell_effect=False):
    numpyro.sample("y", dist.Poisson(off * jnp.exp(_cells(n_units, n_years, cell_effect)[u, t])), obs=y)


def _run(fn, args, seed, chains, warmup, draws):
    mcmc = MCMC(NUTS(fn, target_accept_prob=0.9), num_warmup=warmup, num_samples=draws, num_chains=chains,
                chain_method="sequential", progress_bar=False)
    mcmc.run(jax.random.PRNGKey(seed), *args)
    grouped = mcmc.get_samples(group_by_chain=True)
    s = summary({k: np.asarray(v) for k, v in grouped.items()})
    diag = {"max_rhat": float(max(np.max(v["r_hat"]) for v in s.values())),
            "min_ess": float(min(np.min(v["n_eff"]) for v in s.values()))}
    return {k: np.asarray(v) for k, v in mcmc.get_samples().items()}, diag


def _linear_draws(post, units, years):
    beta = np.concatenate([np.zeros((post["alpha"].shape[0], 1)), post["beta"]], axis=1) \
        if "beta" in post else np.zeros((post["alpha"].shape[0], 1))
    if "mu" in post:
        return {(u, y): post["mu"][:, i, j] for i, u in enumerate(units) for j, y in enumerate(years)}
    return {(u, y): post["theta"][:, i] + beta[:, j] for i, u in enumerate(units) for j, y in enumerate(years)}


def fit_binomial(data: list[dict], years: tuple[int, ...], seed: int, chains: int = 4, warmup: int = 1000,
                 draws: int = 1000, cell_effect: bool = False) -> dict:
    """data: [{unit, year, y, n}] -> {"p": {(unit, year): draws}, "diag": {...}, "units": [...]}."""
    units, ui, yi = _index(data, years)
    obs = [d for d in data if d["y"] is not None and d["n"] and d["year"] in yi]
    args = (np.array([ui[d["unit"]] for d in obs]), np.array([yi[d["year"]] for d in obs]),
            np.array([d["n"] for d in obs], float), np.array([d["y"] for d in obs], float), len(units), len(years), cell_effect)
    post, diag = _run(_binomial_model, args, seed, chains, warmup, draws)
    lin = _linear_draws(post, units, years)
    return {"p": {k: 1 / (1 + np.exp(-v)) for k, v in lin.items()}, "diag": diag, "units": units}


def fit_poisson(data: list[dict], years: tuple[int, ...], seed: int, chains: int = 4, warmup: int = 1000,
                draws: int = 1000, cell_effect: bool = False) -> dict:
    """data: [{unit, year, y, offset}] -> {"rate": {(unit, year): draws}, "diag": {...}, "units": [...]}."""
    units, ui, yi = _index(data, years)
    obs = [d for d in data if d["y"] is not None and d["offset"] and d["year"] in yi]
    args = (np.array([ui[d["unit"]] for d in obs]), np.array([yi[d["year"]] for d in obs]),
            np.array([d["offset"] for d in obs], float), np.array([d["y"] for d in obs], float), len(units),
            len(years), cell_effect)
    post, diag = _run(_poisson_model, args, seed, chains, warmup, draws)
    lin = _linear_draws(post, units, years)
    return {"rate": {k: np.exp(v) for k, v in lin.items()}, "diag": diag, "units": units}


def ppc(fit: dict, data: list[dict], seed: int) -> float:
    """Share of observed binomial counts inside their 95% posterior predictive interval."""
    rng = np.random.default_rng(seed)
    inside = total = 0
    for d in data:
        if d["y"] is None or not d["n"]:
            continue
        rep = rng.binomial(int(d["n"]), fit["p"][(d["unit"], d["year"])])
        lo, hi = np.percentile(rep, [2.5, 97.5])
        inside += lo <= d["y"] <= hi
        total += 1
    return inside / total if total else float("nan")


def ppc_poisson(fit: dict, data: list[dict], seed: int) -> float:
    """Share of observed counts inside their 95% posterior predictive interval (count step)."""
    rng = np.random.default_rng(seed)
    inside = total = 0
    for d in data:
        if d["y"] is None or not d["offset"]:
            continue
        rep = rng.poisson(d["offset"] * fit["rate"][(d["unit"], d["year"])])
        lo, hi = np.percentile(rep, [2.5, 97.5])
        inside += lo <= d["y"] <= hi
        total += 1
    return inside / total if total else float("nan")


def binding_probs(draws: dict[str, dict], bench: dict[str, float]) -> dict[tuple, dict[str, float]]:
    """(unit, year) -> share of draws in which each step (or "none") is the binding step."""
    out = {}
    for key in draws["m4"]:
        mats = np.stack([bench[k] / draws[k][key] for k in STEPS])          # steps x draws
        best = np.argmax(mats, axis=0)
        below = mats.max(axis=0) > 1.0
        probs = {k: float(np.mean(below & (best == i))) for i, k in enumerate(STEPS)}
        probs["none"] = float(np.mean(~below))
        out[key] = probs
    return out
