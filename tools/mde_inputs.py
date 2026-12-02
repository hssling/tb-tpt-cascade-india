"""Write docs/mde.json: the D3 minimum detectable effect from the exposure and outcome marginals (TPT plan Task 5).

The two passes never place exposure and outcome values side by side; only the sets of unit names are intersected
to count n.  Run:  python -I tools/mde_inputs.py
"""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tbtpt import external, mde, quality  # noqa: E402


def exposure_pass() -> dict:
    rows, _ = quality.apply(quality.load_extracted(ROOT / "data" / "extracted" / "cascade_long.csv"))
    ch = mde.exposure_changes(rows)
    return {"units": sorted(ch), "sd": statistics.stdev(ch.values()), "mean": statistics.fmean(ch.values()),
            "n": len(ch)}


def outcome_pass() -> dict:
    notif = {y: {r["state"]: r for r in external.load(f"notif_{y}")} for y in mde.OUTCOME_YEARS}
    paed = {y: {r["state"]: r for r in external.load(f"paed_{y}")} for y in mde.OUTCOME_YEARS}
    ch = mde.outcome_changes(notif, paed)
    return {"units": sorted(ch), "sd": statistics.stdev(ch.values()), "mean": statistics.fmean(ch.values()),
            "n": len(ch)}


x = exposure_pass()
y = outcome_pass()
n = len(set(x.pop("units")) & set(y.pop("units")))
out = {"exposure": {"definition": "change in under-5 TPT coverage (initiated/eligible), 2021 to 2022", **x},
       "outcome": {"definition": "change in child (0-14) share of notifications, 2022 to 2023", **y},
       "n_units_both": n, "alpha": 0.05, "power": 0.80,
       "mde_slope": mde.slope(x["sd"], y["sd"], n),
       "unit_of_slope": "change in child share per 1.0 change in under-5 coverage (proportions)"}
(ROOT / "docs" / "mde.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print(json.dumps(out, indent=2))
