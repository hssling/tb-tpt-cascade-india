"""Deterministic cascade steps, benchmarks, binding step and exact log decomposition (ANALYSIS_PLAN section 3).

TPT starts per notified PBCT index patient = m1 x m2 x m3 x m4 with
m1 = visited / notified_pbct, m2 = hhc_all / visited, m3 = eligible / hhc_all, m4 = initiated / eligible.
"""
from __future__ import annotations

import math

import numpy as np

STEPS = ("m1", "m2", "m3", "m4")
RATIOS = {"m1": ("visited", "notified_pbct"), "m2": ("hhc", "visited"), "m3": ("eligible", "hhc"),
          "m4": ("initiated", "eligible"), "screen": ("screened", "hhc"), "yield": ("diagnosed", "screened")}


def _div(a, b):
    return None if a is None or not b else a / b


def steps(rows: list[dict], year: int, age: str = "all") -> dict[str, dict]:
    """Unit -> {m1..m4, screen, yield, notified, initiated} for one year (India included as a unit)."""
    v: dict[str, dict] = {}
    for r in rows:
        if r["year"] != year or r["age"] not in ("index", age):
            continue
        v.setdefault(r["unit"], {})[r["measure"]] = r["value"]
    out = {}
    for u, d in v.items():
        m = {k: _div(d.get(a), d.get(b)) for k, (a, b) in RATIOS.items()}
        m["notified"], m["initiated"] = d.get("notified_pbct"), d.get("initiated")
        out[u] = m
    return out


def benchmarks(state_steps: dict[str, dict], target: float | None = 0.90, q: float = 75) -> dict[str, float]:
    """75th percentile of the States' observed values for m1-m3; m4 = target (or its 75th percentile if None)."""
    b = {}
    for k in STEPS:
        xs = [m[k] for u, m in state_steps.items() if u != "India" and m.get(k) is not None]
        b[k] = float(np.percentile(xs, q))
    if target is not None:
        b["m4"] = target
    return b


def decompose(m: dict, bench: dict) -> dict:
    """log(metric) - log(benchmark metric) and its exact per-step parts (None if any step is missing)."""
    if any(m.get(k) is None or m[k] <= 0 for k in STEPS):
        return {"log_gap_total": None, **{f"log_gap_{k}": None for k in STEPS}}
    parts = {f"log_gap_{k}": math.log(m[k]) - math.log(bench[k]) for k in STEPS}
    return {"log_gap_total": sum(parts.values()), **parts}


def binding(m: dict, bench: dict) -> str | None:
    """Step with the largest benchmark/m ratio among steps below benchmark; None if none is below."""
    best, ratio = None, 1.0
    for k in STEPS:
        if m.get(k) is not None and m[k] > 0 and bench[k] / m[k] > ratio:
            best, ratio = k, bench[k] / m[k]
    return best
