"""Minimum detectable effect for the D3 first-difference test (TPT plan Task 5; design section 2, D3).

The exposure (change in under-5 TPT coverage, initiated/eligible, 2021 -> 2022) and the outcome (change in the child
share of notifications, child/total, 2022 -> 2023) are summarised in separate passes; they are never joined here.
MDE of the slope = (z_{1-alpha/2} + z_{power}) * sd_y / (sd_x * sqrt(n - 2)).
"""
from __future__ import annotations

import math
from statistics import NormalDist

EXPOSURE_YEARS = (2021, 2022)
OUTCOME_YEARS = (2022, 2023)


def slope(sd_x: float, sd_y: float, n: int, alpha: float = 0.05, power: float = 0.80) -> float:
    if n < 3:
        raise ValueError("at least 3 units are needed")
    z = NormalDist().inv_cdf(1 - alpha / 2) + NormalDist().inv_cdf(power)
    return z * sd_y / (sd_x * math.sqrt(n - 2))


def _coverage(rows: list[dict], year: int) -> dict[str, float]:
    v = {(r["unit"], r["measure"]): r["value"] for r in rows
         if r["year"] == year and r["age"] == "u5" and r["unit"] != "India"}
    out = {}
    for (u, m), x in v.items():
        e = v.get((u, "eligible"))
        if m == "initiated" and x is not None and e:
            out[u] = x / e
    return out


def exposure_changes(rows: list[dict]) -> dict[str, float]:
    """Unit -> change in under-5 TPT coverage between EXPOSURE_YEARS (primary rows; India excluded)."""
    a, b = (_coverage(rows, y) for y in EXPOSURE_YEARS)
    return {u: b[u] - a[u] for u in sorted(set(a) & set(b))}


def _share(notif: dict, paed: dict, year: int) -> dict[str, float]:
    out = {}
    for u, n in notif[year].items():
        p = paed[year].get(u)
        tot = float(n["notif_total"]) if n.get("notif_total") not in ("", None) else None
        ch = float(p["child_total"]) if p and p.get("child_total") not in ("", None) else None
        if u != "India" and tot and ch is not None:
            out[u] = ch / tot
    return out


def outcome_changes(notif: dict, paed: dict) -> dict[str, float]:
    """Unit -> change in child share of notifications between OUTCOME_YEARS. notif/paed: {year: {unit: row}}."""
    a, b = (_share(notif, paed, y) for y in OUTCOME_YEARS)
    return {u: b[u] - a[u] for u in sorted(set(a) & set(b))}
