import numpy as np
import pytest

from tbtpt import panel


def sim(slope=0.5, n=34, seed=3):
    rng = np.random.default_rng(seed)
    dx = {f"S{i}": float(rng.normal(0, 0.15)) for i in range(n)}
    dy = {u: 0.01 + slope * x + float(rng.normal(0, 0.02)) for u, x in dx.items()}
    return dx, dy


def test_fd_recovers_slope():
    dx, dy = sim()
    out = panel.first_difference(dx, dy, n_boot=999, seed=1)
    assert out["lo"] < 0.5 < out["hi"] and out["n"] == 34
    assert out["slope"] == pytest.approx(0.5, abs=0.05)


def test_fd_uses_only_units_in_both():
    dx, dy = sim(n=10)
    dx["extra"] = 0.3
    assert panel.first_difference(dx, dy, n_boot=99, seed=1)["n"] == 10


def test_fd_weighted_differs():
    dx, dy = sim(n=12)
    w = {u: (i + 1) ** 2 for i, u in enumerate(dx)}
    assert panel.first_difference(dx, dy, n_boot=99, seed=1, weights=w)["slope"] != \
        pytest.approx(panel.first_difference(dx, dy, n_boot=99, seed=1)["slope"])


def test_fd_deterministic():
    dx, dy = sim()
    assert panel.first_difference(dx, dy, n_boot=199, seed=5) == panel.first_difference(dx, dy, n_boot=199, seed=5)


def notif_row(total, rate):
    return {"notif_total": str(total), "rate_total": str(rate)}


def test_negative_control_uses_adult():
    out = panel.outcomes({"A": notif_row(1000, 100)}, {"A": {"child_total": "100"}})
    assert out["A"]["child_share"] == pytest.approx(0.1)
    assert out["A"]["adult_rate"] == pytest.approx(900 / 1e6 * 1e5)      # population = 1000 / 100 x 1e5


def test_outcomes_skip_missing_and_india():
    out = panel.outcomes({"A": notif_row(1000, 100), "B": notif_row("", 50), "India": notif_row(10, 1)},
                         {"A": {"child_total": ""}, "B": {"child_total": "5"}, "India": {"child_total": "1"}})
    assert out == {}


def test_pooled_cross_section_recovers_slope_and_year_effect():
    rng = np.random.default_rng(0)
    x, y = {}, {}
    for i in range(30):
        for t, eff in ((2021, 0.0), (2022, 0.03)):
            x[(f"S{i}", t)] = float(rng.uniform(0.2, 0.8))
            y[(f"S{i}", t + 1)] = 0.05 + eff + 0.2 * x[(f"S{i}", t)] + float(rng.normal(0, 0.01))
    out = panel.pooled_cross_section(x, y, years=(2021, 2022), n_boot=499, seed=1)
    assert out["lo"] < 0.2 < out["hi"] and out["n"] == 60 and out["clusters"] == 30
    assert out["year_effects"][2022] == pytest.approx(0.03, abs=0.01)


def ivl(lo, hi):
    return {"lo": lo, "hi": hi, "slope": (lo + hi) / 2}


def test_interpretation_rules():
    exp = {"lo": 0.004, "med": 0.006, "hi": 0.009}
    assert panel.interpret(ivl(-0.02, 0.03), ivl(-5, 5), exp)["rule"] == "i"
    assert panel.interpret(ivl(0.01, 0.03), ivl(1, 5), exp)["rule"] == "ii"
    assert panel.interpret(ivl(0.01, 0.03), ivl(-1, 5), exp)["rule"] == "iii"
    assert panel.interpret(ivl(0.01, 0.03), ivl(-5, -1), exp)["rule"] == "iii"     # opposite sign: not (ii)
    assert panel.interpret(ivl(-0.002, 0.002), ivl(-5, 5), exp)["rule"] == "none"  # 0 in, expected out
    assert panel.interpret(ivl(0.5, 0.9), ivl(-5, 5), exp)["far_above_expected"] is True
    assert panel.interpret(ivl(0.005, 0.03), ivl(-5, 5), exp)["far_above_expected"] is False


def test_child_share_kept_without_printed_rate():
    out = panel.outcomes({"Jammu and Kashmir (incl. Ladakh)": notif_row(1000, "")},
                         {"Jammu and Kashmir (incl. Ladakh)": {"child_total": "50"}})
    assert out["Jammu and Kashmir (incl. Ladakh)"]["child_share"] == pytest.approx(0.05)
    assert out["Jammu and Kashmir (incl. Ladakh)"]["adult_rate"] is None
