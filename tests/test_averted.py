import numpy as np
import pytest

from tbtpt import averted, literature


def rows_for(units_elig: dict, year=2023):
    """Cascade rows with eligible/initiated counts by age: {unit: {age: (eligible, initiated)}}."""
    out = []
    for u, ages in units_elig.items():
        for a, (e, i) in ages.items():
            out.append({"unit": u, "year": year, "age": a, "measure": "eligible", "value": e})
            out.append({"unit": u, "year": year, "age": a, "measure": "initiated", "value": i})
    return out


def test_hand_example():
    assert averted.cases_averted(1000, 0.02, 0.4, 0.8) == pytest.approx(9.6)


def test_extra_starts_never_negative():
    assert np.array_equal(averted.extra_starts(np.array([0.95, 0.5]), 1000, 0.90), np.array([0.0, 400.0]))


def test_zero_gap_zero_averted():
    rows = rows_for({"A": {"u5": (100, 95), "5p": (1000, 950)}})
    m = {a: {("A", 2023): np.full(50, 0.95)} for a in ("u5", "5p")}
    out = averted.by_state(m, rows, 2023, n=500, seed=1)["A"]
    assert out["extra_starts"]["hi"] == 0 and out["cases"]["hi"] == 0


def test_by_state_scales_with_gap_and_reports_deaths():
    rows = rows_for({"A": {"u5": (1000, 500), "5p": (10000, 2000)}})
    m = {"u5": {("A", 2023): np.full(50, 0.5)}, "5p": {("A", 2023): np.full(50, 0.2)}}
    out = averted.by_state(m, rows, 2023, n=2000, seed=1, burden={"A": {"incidence": 1e5, "cfr": 0.1}})["A"]
    assert out["extra_starts"]["med"] == pytest.approx(0.4 * 1000 + 0.7 * 10000)
    assert out["deaths"]["med"] == pytest.approx(0.1 * out["cases"]["med"], rel=0.02)
    assert out["cases"]["lo"] < out["cases"]["med"] < out["cases"]["hi"]


def test_deterministic_with_seed():
    rows = rows_for({"A": {"u5": (1000, 500), "5p": (10000, 2000)}})
    m = {a: {("A", 2023): np.linspace(0.1, 0.5, 40)} for a in ("u5", "5p")}
    assert averted.by_state(m, rows, 2023, n=300, seed=4) == averted.by_state(m, rows, 2023, n=300, seed=4)


def test_lognormal_draws_match_value_and_bounds():
    v = literature.get("tpt_rr")
    x = averted.draws_for("tpt_rr", 200_000, np.random.default_rng(0))
    assert np.median(x) == pytest.approx(v["value"], rel=0.01)
    lo, hi = np.percentile(x, [2.5, 97.5])
    assert lo == pytest.approx(v["low"], rel=0.05) and hi == pytest.approx(v["high"], rel=0.05)


def test_beta_draws_mean_is_value_and_inside_unit_interval():
    x = averted.draws_for("tpt_completion", 200_000, np.random.default_rng(0))
    assert x.mean() == pytest.approx(literature.get("tpt_completion")["value"], abs=0.005)
    assert x.min() > 0 and x.max() < 1


def test_fixed_input_is_constant():
    assert np.all(averted.draws_for("target_initiation", 10, np.random.default_rng(0)) == 0.90)


def test_shared_gbd_unit_apportioned():
    inc = {("Other Union Territories", 2023): (1000.0, 0, 0, ""), ("Goa", 2023): (500.0, 0, 0, "")}
    deaths = {("Other Union Territories", 2023): (100.0, 0, 0, ""), ("Goa", 2023): (25.0, 0, 0, "")}
    pop = {"Chandigarh": 3e5, "Puducherry": 7e5, "Goa": 1.5e6}
    b = averted.state_burden(inc, deaths, pop, 2023)
    assert b["Chandigarh"]["incidence"] == pytest.approx(300.0)
    assert b["Puducherry"]["incidence"] == pytest.approx(700.0)
    assert b["Goa"]["incidence"] == pytest.approx(500.0)
    assert b["Chandigarh"]["cfr"] == pytest.approx(0.1) and b["Goa"]["cfr"] == pytest.approx(0.05)


def test_d2_share_current_below_target():
    rows = rows_for({"A": {"u5": (1000, 500), "5p": (10000, 2000)}})
    out = averted.d2_share(rows, 2023, {"A": {"incidence": 5000.0, "cfr": 0.1}}, n=2000, seed=1)["A"]
    assert 0 < out["share_current"]["med"] < out["share_target"]["med"]
    # point check: current starts only; prog/rr/completion at central values
    lit = {k: literature.get(k)["value"] for k in ("prog_u5_2y", "prog_5p_2y", "tpt_rr", "tpt_completion")}
    point = (500 * lit["prog_u5_2y"] + 2000 * lit["prog_5p_2y"]) * (1 - lit["tpt_rr"]) * lit["tpt_completion"] / 10000
    assert out["share_current"]["point"] == pytest.approx(point)


def test_expected_slope_point():
    rows = rows_for({"India": {"u5": (200_000, 100_000)}}, year=2022)
    out = averted.expected_slope(rows, notif_next=2_000_000.0, exposure_year=2022, n=2000, seed=1)
    lit = {k: literature.get(k)["value"] for k in ("prog_u5_2y", "tpt_rr", "tpt_completion")}
    point = 200_000 * lit["prog_u5_2y"] / 2 * (1 - lit["tpt_rr"]) * lit["tpt_completion"] / 2_000_000
    assert out["point"] == pytest.approx(point) and out["lo"] < out["med"] < out["hi"]


FIX = {"prog_u5_2y": 0.02, "prog_5p_2y": 0.02, "tpt_rr": 0.4, "tpt_completion": 0.8}


def test_override_fixes_inputs():
    rows = rows_for({"A": {"u5": (1000, 500), "5p": (0, 0)}})
    m = {a: {("A", 2023): np.full(10, 0.5)} for a in ("u5", "5p")}
    out = averted.by_state(m, rows, 2023, n=200, seed=1, override=FIX)["A"]
    assert out["cases"]["lo"] == out["cases"]["hi"] == pytest.approx(400 * 0.02 * 0.6 * 0.8)


def test_benchmark_scenario_hand_example():
    k = ("A", 2023)
    rows = rows_for({"A": {"u5": (200, 100), "5p": (600, 120)}}) + [
        {"unit": "A", "year": 2023, "age": "index", "measure": "notified_pbct", "value": 1000},
        {"unit": "A", "year": 2023, "age": "u5", "measure": "hhc", "value": 200},
        {"unit": "A", "year": 2023, "age": "all", "measure": "hhc", "value": 1000}]
    steps = {"m1": {k: np.full(5, 0.5)}, "m2": {k: np.full(5, 2.0)}, "m3": {k: np.full(5, 0.8)}}
    m4 = {"u5": {k: np.full(5, 0.5)}, "5p": {k: np.full(5, 0.2)}}
    bench = {"m1": 0.9, "m2": 3.0, "m3": 0.9, "m4": 0.9}
    out = averted.benchmark_scenario(steps, m4, rows, 2023, bench, n=100, seed=1, override=FIX)["A"]
    # extra eligible = 1000*.9*3*.9 - 1000*.5*2*.8 = 1630, u5 share of listed contacts 0.2
    starts = (200 + 0.2 * 1630) * 0.9 - 100 + (600 + 0.8 * 1630) * 0.9 - 120
    assert out["extra_starts"]["med"] == pytest.approx(starts)
    assert out["cases"]["med"] == pytest.approx(starts * 0.02 * 0.6 * 0.8)


def test_populations_fallbacks():
    notif = {2022: [{"state": "Bihar", "notif_total": "100", "rate_total": "10"},
                    {"state": "Jammu and Kashmir (incl. Ladakh)", "notif_total": "50", "rate_total": ""},
                    {"state": "Lakshadweep", "notif_total": "11", "rate_total": "16.5"},
                    {"state": "India", "notif_total": "1", "rate_total": "1"}],
             2023: [{"state": "Bihar", "notif_total": "120", "rate_total": "10"},
                    {"state": "Jammu and Kashmir (incl. Ladakh)", "notif_total": "55", "rate_total": ""},
                    {"state": "Lakshadweep", "notif_total": "", "rate_total": "9"}]}
    gpop = {("Jammu & Kashmir and Ladakh", 2022, "Both", "All ages"): 1.4e7,
            ("Jammu & Kashmir and Ladakh", 2023, "Both", "All ages"): 1.5e7}
    pop, src = averted.populations(notif, gpop)
    assert pop[2023]["Bihar"] == pytest.approx(1.2e6) and src[2023]["Bihar"] == "notifications/rate"
    assert pop[2023]["Jammu and Kashmir (incl. Ladakh)"] == 1.5e7 and src[2023]["Jammu and Kashmir (incl. Ladakh)"] == "GBD"
    assert pop[2023]["Lakshadweep"] == pytest.approx(11 / 16.5 * 1e5) and src[2023]["Lakshadweep"] == "nearest year 2022"
    assert "India" not in pop[2022]


def test_all_states_total_keeps_joint_posterior():
    # States A and B have perfectly anti-correlated posterior draws of m4: their summed gap is constant
    d = np.linspace(0.1, 0.5, 41)
    rows = rows_for({"A": {"u5": (1000, 0), "5p": (0, 0)}, "B": {"u5": (1000, 0), "5p": (0, 0)}})
    m = {"u5": {("A", 2023): d, ("B", 2023): d[::-1]}, "5p": {("A", 2023): d, ("B", 2023): d}}
    tot = averted.by_state(m, rows, 2023, n=2000, seed=1)[averted.TOTAL]["extra_starts"]
    assert tot["lo"] == pytest.approx(tot["hi"])


def test_benchmark_scenario_has_total_with_interval():
    k = ("A", 2023)
    rows = rows_for({"A": {"u5": (200, 100), "5p": (600, 120)}}) + [
        {"unit": "A", "year": 2023, "age": "index", "measure": "notified_pbct", "value": 1000},
        {"unit": "A", "year": 2023, "age": "u5", "measure": "hhc", "value": 200},
        {"unit": "A", "year": 2023, "age": "all", "measure": "hhc", "value": 1000}]
    steps = {"m1": {k: np.linspace(0.4, 0.6, 9)}, "m2": {k: np.full(9, 2.0)}, "m3": {k: np.full(9, 0.8)}}
    m4 = {"u5": {k: np.full(9, 0.5)}, "5p": {k: np.full(9, 0.2)}}
    out = averted.benchmark_scenario(steps, m4, rows, 2023, {"m1": 0.9, "m2": 3.0, "m3": 0.9, "m4": 0.9},
                                     n=500, seed=1)
    t = out[averted.TOTAL]["cases"]
    assert t["lo"] < t["med"] < t["hi"]
