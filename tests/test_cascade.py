import math

import pytest

from tbtpt import cascade


def rows(unit="Goa", year=2023, **v):
    base = dict(notified_pbct=100.0, visited=80.0, hhc=320.0, eligible=300.0, initiated=150.0, screened=310.0,
                diagnosed=3.0)
    base.update(v)
    out = []
    for m, x in base.items():
        age = "index" if m in ("notified_pbct", "visited") else "all"
        out.append({"unit": unit, "year": year, "age": age, "measure": m, "value": x})
    return out


def test_product_identity():
    m = cascade.steps(rows(), 2023)["Goa"]
    assert m["m1"] * m["m2"] * m["m3"] * m["m4"] * m["notified"] == pytest.approx(m["initiated"])
    assert m["screen"] == pytest.approx(310 / 320) and m["yield"] == pytest.approx(3 / 310)


def test_missing_step_is_none():
    assert cascade.steps(rows(eligible=None), 2023)["Goa"]["m3"] is None


def test_decomposition_exact():
    m = cascade.steps(rows(), 2023)["Goa"]
    bench = {"m1": 0.95, "m2": 4.5, "m3": 0.99, "m4": 0.90}
    d = cascade.decompose(m, bench)
    assert sum(d[f"log_gap_{k}"] for k in cascade.STEPS) == pytest.approx(d["log_gap_total"], abs=1e-12)
    assert d["log_gap_m4"] == pytest.approx(math.log(0.5) - math.log(0.9))


def test_binding_is_largest_shortfall():
    m = cascade.steps(rows(), 2023)["Goa"]
    assert cascade.binding(m, {"m1": 0.95, "m2": 4.5, "m3": 0.99, "m4": 0.90}) == "m4"


def test_binding_none_when_all_at_benchmark():
    m = cascade.steps(rows(), 2023)["Goa"]
    assert cascade.binding(m, {"m1": 0.5, "m2": 1.0, "m3": 0.5, "m4": 0.4}) is None


def test_benchmarks_75th_percentile_and_target():
    st = {f"S{i}": {"m1": i / 10, "m2": float(i), "m3": i / 10, "m4": i / 10} for i in range(1, 6)}
    b = cascade.benchmarks(st, target=0.9)
    assert b["m1"] == pytest.approx(0.4) and b["m2"] == pytest.approx(4.0) and b["m4"] == 0.9
    assert cascade.benchmarks(st, target=None)["m4"] == pytest.approx(0.4)
