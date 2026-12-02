import numpy as np
import pytest

from tbtpt import literature, yieldcal

RATE = {("Other Union Territories", 2023): 100.0, ("India", 2023): 200.0, ("Assam", 2023): 300.0}


def test_ntps_state_and_group_member():
    assert yieldcal.state_prevalence("Bihar") == (327.0, 236.0, 417.0, "NTPS")
    assert yieldcal.state_prevalence("Goa") == (161.0, 105.0, 218.0, "NTPS")            # Maharashtra;Goa group
    assert yieldcal.state_prevalence("Jammu and Kashmir (incl. Ladakh)")[3] == "NTPS"


def test_model_scaled_label():
    nat = literature.get("ntps_prev_national")
    v, lo, hi, label = yieldcal.state_prevalence("Lakshadweep", inc_rate=RATE, year=2023)
    assert label == "model-scaled"
    assert (v, lo, hi) == pytest.approx((nat["value"] / 2, nat["low"] / 2, nat["high"] / 2))


def test_model_scaled_needs_rates():
    with pytest.raises(KeyError):
        yieldcal.state_prevalence("Lakshadweep")


def test_missed_cases_hand_example():
    assert yieldcal.under_detection(0.01, 0.004, 10_000) == pytest.approx(60.0)
    assert yieldcal.ceiling(0.02, 0.01, 10_000) == pytest.approx(100.0)


def rows(unit, screened, diagnosed, year=2023):
    return [{"unit": unit, "year": year, "age": "all", "measure": "screened", "value": screened},
            {"unit": unit, "year": year, "age": "all", "measure": "diagnosed", "value": diagnosed}]


def test_layer_order_and_outputs():
    r = rows("Bihar", 100_000, 300) + rows("Lakshadweep", 1000, 1)
    yd = {("Bihar", 2023): np.full(40, 0.003), ("Lakshadweep", 2023): np.full(40, 0.001)}
    out = yieldcal.layers(r, 2023, yd, n=3000, seed=1, inc_rate=RATE, keep_draws=True)
    for u in ("Bihar", "Lakshadweep"):
        d = out[u]["_draws"]
        assert np.all(d["E2"] <= d["E1"])
    b = out["Bihar"]
    assert b["label"] == "NTPS" and out["Lakshadweep"]["label"] == "model-scaled"
    assert b["observed"]["med"] == pytest.approx(0.003)
    assert b["o_e2"]["med"] == pytest.approx(0.003 / b["E2"]["med"], rel=0.05)
    assert b["under_detection"]["med"] == pytest.approx((b["E2"]["med"] - 0.003) * 100_000, rel=0.05)


def test_layers_skip_unit_without_counts_or_draws():
    r = rows("Bihar", None, 300) + rows("Assam", 5000, 10)
    out = yieldcal.layers(r, 2023, {("Assam", 2023): np.full(10, 0.002)}, n=100, seed=1, inc_rate=RATE)
    assert set(out) == {"Assam"} and "_draws" not in out["Assam"]


def test_deterministic_with_seed():
    r = rows("Bihar", 100_000, 300)
    yd = {("Bihar", 2023): np.linspace(0.002, 0.004, 30)}
    assert yieldcal.layers(r, 2023, yd, n=500, seed=2) == yieldcal.layers(r, 2023, yd, n=500, seed=2)


def test_group_members_share_one_prevalence_draw():
    # Maharashtra and Goa form one NTPS unit: one estimate, so one set of draws
    r = rows("Maharashtra", 100_000, 300) + rows("Goa", 1000, 2)
    yd = {("Maharashtra", 2023): np.full(10, 0.003), ("Goa", 2023): np.full(10, 0.002)}
    out = yieldcal.layers(r, 2023, yd, n=500, seed=1, keep_draws=True)
    assert np.array_equal(out["Maharashtra"]["_draws"]["E1"], out["Goa"]["_draws"]["E1"])
