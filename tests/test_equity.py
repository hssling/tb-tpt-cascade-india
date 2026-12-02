import pytest

from tbtpt import equity


def test_ci_equal_distribution_zero():
    out = {u: 50.0 for u in "ABCD"}
    assert equity.concentration_index(out, {"A": 1, "B": 2, "C": 3, "D": 4}, {u: 1.0 for u in "ABCD"}) \
        == pytest.approx(0.0)


def test_ci_sign():
    rank = {"A": 1, "B": 2, "C": 3, "D": 4}
    w = {u: 1.0 for u in "ABCD"}
    up = equity.concentration_index({"A": 1, "B": 2, "C": 3, "D": 4}, rank, w)
    down = equity.concentration_index({"A": 4, "B": 3, "C": 2, "D": 1}, rank, w)
    assert up > 0 and down == pytest.approx(-up)


def test_ci_hand_value():
    # equal weights, R = 1/8, 3/8, 5/8, 7/8; h = 1..4, mean 2.5 -> C = 2 * mean((h - 2.5)(R - 0.5)) / 2.5 = 0.25
    assert equity.concentration_index({"A": 1, "B": 2, "C": 3, "D": 4}, {"A": 1, "B": 2, "C": 3, "D": 4},
                                      {u: 1.0 for u in "ABCD"}) == pytest.approx(0.25)


def test_ci_population_weights_matter():
    rank = {"A": 1, "B": 2}
    h = {"A": 1.0, "B": 3.0}
    assert equity.concentration_index(h, rank, {"A": 1, "B": 1}) != \
        pytest.approx(equity.concentration_index(h, rank, {"A": 1, "B": 9}))


def test_bootstrap_interval_contains_estimate_and_is_deterministic():
    rank = {f"S{i}": i for i in range(20)}
    h = {f"S{i}": 10 + i for i in range(20)}
    w = {f"S{i}": 1.0 + i % 3 for i in range(20)}
    a = equity.concentration_with_ci(h, rank, w, n_boot=499, seed=1)
    assert a["lo"] <= a["ci"] <= a["hi"] and a["n"] == 20
    assert a == equity.concentration_with_ci(h, rank, w, n_boot=499, seed=1)


def test_ci_hand_value_unequal_weights():
    # W = 4; R_A = 0.5/4 = 0.125, R_B = (4 - 1.5)/4 = 0.625; mu = 10/4 = 2.5
    # sum w(h - mu)(R - 0.5) = 1(-1.5)(-0.375) + 3(0.5)(0.125) = 0.75 -> C = 2 * 0.75 / (4 * 2.5) = 0.15
    assert equity.concentration_index({"A": 1.0, "B": 3.0}, {"A": 1, "B": 2}, {"A": 1.0, "B": 3.0}) \
        == pytest.approx(0.15)
