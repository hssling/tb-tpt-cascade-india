"""Read GBD 2023 Results Tool downloads (plan Task 3).

The downloads are not redistributed. Each user places the zips from the GBD Results Tool in data_raw/gbd/; their
SHA-256 values are recorded in data/gbd_manifest.csv with the query that produced them, and read() refuses a listed
file whose hash differs. Rows are returned long:
    unit, year, measure, cause, rei, sex, age, metric, val, lo, hi
`unit` is the GBD location mapped by tbtpt.units (an unmapped location raises). `rei` is the risk name ('' for cause
downloads).

Total TB deaths follow the End TB counting (design 5.6, call 1): "Tuberculosis" (HIV-negative) plus the three GBD
causes "HIV/AIDS - ... Tuberculosis". Their uncertainty intervals are combined conservatively as the sums of the
bounds (flag `ui_sum_of_bounds`), since GBD draws are not available from the tool.
"""
from __future__ import annotations

import csv
import hashlib
import io
import zipfile
from pathlib import Path

from tbtpt import units

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data_raw" / "gbd"
MANIFEST = ROOT / "data" / "gbd_manifest.csv"

TB = "Tuberculosis"
HIV_TB = ("HIV/AIDS - Drug-susceptible Tuberculosis",
          "HIV/AIDS - Multidrug-resistant Tuberculosis without extensive drug resistance",
          "HIV/AIDS - Extensively drug-resistant Tuberculosis")
TOTAL_TB_CAUSES = (TB, *HIV_TB)


def file_sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _manifest() -> dict[str, dict]:
    with open(MANIFEST, encoding="utf-8", newline="") as f:
        return {r["file"]: r for r in csv.DictReader(f)}


def _csv_text(path: Path) -> str:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            members = [n for n in z.namelist() if n.endswith(".csv")]
            if len(members) != 1:
                raise ValueError(f"{path.name}: expected one CSV, found {members}")
            return z.read(members[0]).decode("utf-8-sig")
    return path.read_text(encoding="utf-8-sig")


def read(paths: list[Path], verify: bool = True) -> list[dict]:
    """Long rows from GBD CSVs or zips. With verify, every file must be in the manifest with a matching SHA-256."""
    man = _manifest() if verify else {}
    out = []
    for p in map(Path, paths):
        if verify:
            if p.name not in man:
                raise KeyError(f"{p.name} is not in {MANIFEST.name}")
            got = file_sha(p)
            if got != man[p.name]["sha256"]:
                raise ValueError(f"{p.name}: SHA-256 {got} does not match the manifest ({man[p.name]['sha256']})")
        for r in csv.DictReader(io.StringIO(_csv_text(p))):
            out.append({"unit": units.to_unit(r["location_name"], f"GBD file {p.name}"), "year": int(r["year"]),
                        "measure": r["measure_name"], "cause": r["cause_name"], "rei": r.get("rei_name", ""),
                        "sex": r["sex_name"], "age": r["age_name"], "metric": r["metric_name"],
                        "val": float(r["val"]), "lo": float(r["lower"]), "hi": float(r["upper"])})
    return out


def require(rows: list[dict], causes=(), ages=(), years=()) -> None:
    """Raise KeyError naming any requested cause, age group or year absent from the rows."""
    missing = []
    for field, wanted in (("cause", causes), ("age", ages), ("year", years)):
        have = {r[field] for r in rows}
        missing += [f"{field} {w!r}" for w in wanted if w not in have]
    if missing:
        raise KeyError("missing from the GBD rows: " + ", ".join(missing))


def sum_causes(rows: list[dict], causes, measure: str = "Deaths", metric: str = "Number", sex: str = "Both",
               age: str = "All ages") -> dict[tuple[str, int], tuple[float, float, float, str]]:
    """{(unit, year): (val, lo, hi, flag)} summed over `causes`; every cause must be present for every key."""
    causes = tuple(causes)
    if metric == "Percent":
        raise ValueError("Percent values are shares of different totals and cannot be summed")
    parts: dict[tuple[str, int], dict[str, dict]] = {}
    for r in rows:
        if (r["measure"], r["metric"], r["sex"], r["age"], r["rei"]) == (measure, metric, sex, age, "") \
                and r["cause"] in causes:
            parts.setdefault((r["unit"], r["year"]), {})[r["cause"]] = r
    if not parts:
        raise KeyError(f"no rows for {measure}, {metric}, {sex}, {age}")
    out = {}
    for key, by_cause in sorted(parts.items()):
        miss = [c for c in causes if c not in by_cause]
        if miss:
            raise KeyError(f"{key}: cause(s) missing: {', '.join(miss)}")
        rs = [by_cause[c] for c in causes]
        out[key] = (sum(r["val"] for r in rs), sum(r["lo"] for r in rs), sum(r["hi"] for r in rs),
                    "ui_sum_of_bounds" if len(rs) > 1 else "")
    return out


def total_tb(rows: list[dict], measure: str = "Deaths", metric: str = "Number", sex: str = "Both",
             age: str = "All ages") -> dict[tuple[str, int], tuple[float, float, float, str]]:
    """{(unit, year): (val, lo, hi, flag)} of TB plus HIV-associated TB; every cause must be present for every key."""
    return sum_causes(rows, TOTAL_TB_CAUSES, measure, metric, sex, age)


def population(rows: list[dict]) -> dict[tuple[str, int, str, str], float]:
    """{(unit, year, sex, age): population} = deaths number / deaths rate x 100 000 (cause Tuberculosis)."""
    num, rate = {}, {}
    for r in rows:
        if r["measure"] == "Deaths" and r["cause"] == TB and r["rei"] == "":
            key = (r["unit"], r["year"], r["sex"], r["age"])
            if r["metric"] == "Number":
                num[key] = r["val"]
            elif r["metric"] == "Rate":
                rate[key] = r["val"]
    return {k: num[k] / rate[k] * 1e5 for k in num if rate.get(k)}


def states_vs_india(totals: dict[tuple[str, int], tuple], tol: float = 0.01) -> dict[int, dict]:
    """Per year: sum over the subnational units / India, and whether it is within `tol` of 1."""
    out = {}
    for y in sorted({y for _, y in totals}):
        nat = totals.get((units.NATIONAL, y))
        sub = [v for (u, yy), v in totals.items() if yy == y and u != units.NATIONAL]
        if nat is None or not sub:
            continue
        ratio = sum(v[0] for v in sub) / nat[0]
        out[y] = {"ratio": ratio, "n_units": len(sub), "ok": abs(ratio - 1) <= tol}
    return out
