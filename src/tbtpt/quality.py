"""Data-quality rules for the extracted cascade (TPT plan Task 3; design section 4, rules fixed 1 Dec 2026).

Primary rule: a count larger than its denominator (STEP_DEN) is impossible and set to missing, and so is "NA";
a count whose printed percentage disagrees with the recomputed one by more than 1 point is kept and flagged.
Extraction flags (short_row, long_row, age_sum) are carried. Two patterns are not cell errors and are recorded but
not used to drop data: a missing value whose upstream count (UPSTREAM) is 0 ("na_structural", e.g. treated when none were
diagnosed), and a printed-percentage disagreement affecting at least half of the States in one column
("column_pct_pattern", one row with unit "ALL"). Sensitivity: drop every State-year with any other flag.

Run:  python -I tools/quality_flags.py   (writes data/extracted/flags.csv)
"""
from __future__ import annotations

import csv
from pathlib import Path

STEP_DEN = {"screened": "hhc", "eligible": "hhc", "initiated": "eligible", "symptomatic": "screened",
            "evaluated": "symptomatic", "diagnosed": "screened", "treated": "diagnosed",
            "tbi_positive": "tbi_tested", "visited": "notified_pbct"}
UPSTREAM = {"diagnosed": "evaluated", "treated": "diagnosed", "evaluated": "symptomatic",
            "tbi_positive": "tbi_tested", "initiated": "eligible"}   # an NA here is structural if this count is 0
PCT_DEN = {"screened": "hhc", "initiated": "eligible", "visited": "notified_pbct"}   # printed % with a stated base
CARRIED = ("short_row", "long_row", "age_sum")
PCT_TOL = 1.0
COLUMN_SHARE = 0.5
COLUMN_MIN = 5
NOT_SENSITIVE = {"na_structural", "column_pct_pattern"}


def _num(s: str) -> float | None:
    return float(s) if s not in ("", None) else None


def load_extracted(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["year"] = int(r["year"])
        r["value"] = _num(r["value"])
        r["printed_pct"] = _num(r["printed_pct"])
    return rows


def apply(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """(primary rows with impossible and NA values missing, flag rows {unit, year, age, measure, rule, detail})."""
    primary = [dict(r) for r in rows]
    val = {(r["unit"], r["year"], r["age"], r["measure"]): r["value"] for r in rows}
    flags = []

    def flag(r, rule, detail=""):
        flags.append({"unit": r["unit"], "year": r["year"], "age": r["age"], "measure": r["measure"], "rule": rule,
                      "detail": detail})

    for r in primary:
        for rule in CARRIED:
            if rule in r.get("flag", "").split(";"):
                flag(r, rule)
        key = (r["unit"], r["year"], r["age"])
        if r["value"] is None:
            if r["measure"].startswith("avg_") and "merged_rows" in r.get("flag", ""):
                continue                     # averages are not summed across merged rows (by design)
            if not any(x in r.get("flag", "") for x in ("short_row", "long_row")):
                flag(r, "na_structural" if val.get((*key, UPSTREAM.get(r["measure"], ""))) == 0 else "na")
            continue
        den = val.get((*key, STEP_DEN.get(r["measure"], "")))
        if den is not None and r["value"] > den:
            flag(r, "impossible", f"{r['measure']} {r['value']:g} > {STEP_DEN[r['measure']]} {den:g}")
            r["value"] = None
            continue
        pden = val.get((*key, PCT_DEN.get(r["measure"], "")))
        if pden and r.get("printed_pct") is not None:
            got = 100 * r["value"] / pden
            if abs(got - r["printed_pct"]) > PCT_TOL:
                flag(r, "pct_mismatch", f"recomputed {got:.1f}% vs printed {r['printed_pct']:g}%")
    return primary, _collapse_columns(primary, flags)


def _collapse_columns(rows: list[dict], flags: list[dict]) -> list[dict]:
    """Replace per-State pct_mismatch flags by one column_pct_pattern flag where they cover >= COLUMN_SHARE of the
    States printing a percentage in that column (at least COLUMN_MIN of them)."""
    printed: dict[tuple, int] = {}
    for r in rows:
        if r.get("printed_pct") is not None and r["measure"] in PCT_DEN and r["unit"] != "India":
            k = (r["year"], r["age"], r["measure"])
            printed[k] = printed.get(k, 0) + 1
    mism: dict[tuple, list] = {}
    for f in flags:
        if f["rule"] == "pct_mismatch" and f["unit"] != "India":
            mism.setdefault((f["year"], f["age"], f["measure"]), []).append(f)
    pattern = {k for k, fs in mism.items() if printed.get(k, 0) >= COLUMN_MIN and len(fs) >= COLUMN_SHARE * printed[k]}
    out = [f for f in flags if not (f["rule"] == "pct_mismatch" and (f["year"], f["age"], f["measure"]) in pattern)]
    for k in sorted(pattern):
        out.append({"unit": "ALL", "year": k[0], "age": k[1], "measure": k[2], "rule": "column_pct_pattern",
                    "detail": f"{len(mism[k])} of {printed[k]} States' printed % disagree with the counts"})
    return out


def drop_flagged_state_years(rows: list[dict], flags: list[dict]) -> list[dict]:
    bad = {(f["unit"], f["year"]) for f in flags if f["rule"] not in NOT_SENSITIVE}
    return [r for r in rows if (r["unit"], r["year"]) not in bad]


FLAG_FIELDS = ("unit", "year", "age", "measure", "rule", "detail")


def write_flags(flags: list[dict], out: Path) -> int:
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FLAG_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(flags)
    return len(flags)
