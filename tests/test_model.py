import numpy as np
import pytest

from tbtpt import model

FAST = dict(chains=2, warmup=300, draws=300)


def sim(seed=1, units=20):
    rng = np.random.default_rng(seed)
    truth = {}
    data = []
    for i in range(units):
        p = 1 / (1 + np.exp(-rng.normal(0.0, 0.8)))
        for t in (2022, 2023):
            n = int(rng.integers(2000, 20000))
            truth[(f"S{i}", t)] = p
            data.append({"unit": f"S{i}", "year": t, "y": int(rng.binomial(n, p)), "n": n})
    return data, truth


@pytest.fixture(scope="module")
def fitted():
    data, truth = sim()
    return model.fit_binomial(data, years=(2022, 2023), seed=7, **FAST), truth


def test_recovers_simulated_proportions(fitted):
    fit, truth = fitted
    for k, p in truth.items():
        assert abs(fit["p"][k].mean() - p) < 0.02, k


def test_diagnostics_reported(fitted):
    fit, _ = fitted
    assert fit["diag"]["max_rhat"] < 1.05 and fit["diag"]["min_ess"] > 50


@pytest.mark.parametrize("cell_effect", [False, True])
def test_small_unit_shrunk(cell_effect):
    data, _ = sim()
    data.append({"unit": "Tiny", "year": 2023, "y": 20, "n": 20})
    fit = model.fit_binomial(data, years=(2022, 2023), seed=7, cell_effect=cell_effect, **FAST)
    m = fit["p"][("Tiny", 2023)].mean()
    grand = np.mean([d["y"] / d["n"] for d in data[:-1]])
    assert m < 1.0 and abs(m - grand) < abs(1.0 - grand)


@pytest.mark.parametrize("cell_effect", [False, True])
def test_missing_cell_skipped(cell_effect):
    data, _ = sim()
    data.append({"unit": "Gap", "year": 2023, "y": None, "n": 500})
    data.append({"unit": "Gap", "year": 2022, "y": 250, "n": 500})
    fit = model.fit_binomial(data, years=(2022, 2023), seed=7, cell_effect=cell_effect, **FAST)
    assert ("Gap", 2023) in fit["p"] and np.isfinite(fit["p"][("Gap", 2023)]).all()


def test_deterministic_with_seed():
    data, _ = sim(units=6)
    a = model.fit_binomial(data, years=(2022, 2023), seed=3, **FAST)
    b = model.fit_binomial(data, years=(2022, 2023), seed=3, **FAST)
    assert np.array_equal(a["p"][("S0", 2022)], b["p"][("S0", 2022)])


def test_poisson_rate_recovered():
    rng = np.random.default_rng(2)
    data = [{"unit": f"S{i}", "year": t, "y": int(rng.poisson(1000 * 3.5)), "offset": 1000.0}
            for i in range(10) for t in (2022, 2023)]
    fit = model.fit_poisson(data, years=(2022, 2023), seed=7, **FAST)
    assert abs(fit["rate"][("S0", 2022)].mean() - 3.5) < 0.15


def test_ppc_share_in_unit_interval(fitted):
    fit, _ = fitted
    data, _ = sim()
    s = model.ppc(fit, data, seed=1)
    assert 0.0 <= s <= 1.0


def test_binding_probs_sum_to_one():
    d = {k: {("A", 2023): np.array(v)} for k, v in
         {"m1": [0.5, 0.9], "m2": [4.0, 4.0], "m3": [0.9, 0.9], "m4": [0.8, 0.3]}.items()}
    p = model.binding_probs(d, {"m1": 0.95, "m2": 4.0, "m3": 0.95, "m4": 0.9})[("A", 2023)]
    assert p["m1"] == 0.5 and p["m4"] == 0.5 and sum(p.values()) == pytest.approx(1.0)


def sim_cells(seed=5, units=20):
    """State trajectories differ between years (State-year deviations), as in the programme data."""
    rng = np.random.default_rng(seed)
    data, truth = [], {}
    for i in range(units):
        a = rng.normal(-1.0, 0.8)
        for t in (2022, 2023):
            p = 1 / (1 + np.exp(-(a + 0.2 * (t == 2023) + rng.normal(0, 0.4))))
            n = int(rng.integers(5000, 50000))
            truth[(f"S{i}", t)] = p
            data.append({"unit": f"S{i}", "year": t, "y": int(rng.binomial(n, p)), "n": n})
    return data, truth


def test_cell_effect_fits_divergent_trajectories():
    data, truth = sim_cells()
    fit = model.fit_binomial(data, years=(2022, 2023), seed=7, cell_effect=True, **FAST)
    assert max(abs(fit["p"][k].mean() - p) for k, p in truth.items()) < 0.02   # binomial SE ~0.0065 at n=5000
    assert model.ppc(fit, data, seed=1) >= 0.9


def test_without_cell_effect_ppc_fails_on_divergent_trajectories():
    data, _ = sim_cells()
    fit = model.fit_binomial(data, years=(2022, 2023), seed=7, **FAST)
    assert model.ppc(fit, data, seed=1) < 0.7


def test_poisson_cell_effect_runs():
    rng = np.random.default_rng(2)
    data = [{"unit": f"S{i}", "year": t, "y": int(rng.poisson(1000 * rng.uniform(2, 5))), "offset": 1000.0}
            for i in range(10) for t in (2022, 2023)]
    fit = model.fit_poisson(data, years=(2022, 2023), seed=7, cell_effect=True, **FAST)
    assert model.ppc_poisson(fit, data, seed=1) >= 0.9
