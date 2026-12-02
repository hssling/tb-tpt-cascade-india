"""Verified literature and survey inputs (TPT plan Task 4; checks in docs/literature_check.md).

data/external/literature_inputs.csv: key, value, low, high, distribution, unit, source, doi, quote_or_table, page,
verified_on. Values are floats; `distribution` is lognormal (ratios, risks), beta (proportions) or fixed.
"""
from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "data" / "external" / "literature_inputs.csv"


def _rows() -> dict[str, dict]:
    with open(PATH, encoding="utf-8", newline="") as f:
        out = {}
        for r in csv.DictReader(f):
            for k in ("value", "low", "high"):
                r[k] = float(r[k])
            out[r["key"]] = r
    return out


def keys() -> list[str]:
    return list(_rows())


def get(key: str) -> dict:
    rows = _rows()
    if key not in rows:
        raise KeyError(f"literature input {key!r} is not in {PATH.name}")
    return rows[key]
