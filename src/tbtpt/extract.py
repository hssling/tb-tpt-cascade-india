"""Extract the household-contact tables from the India TB Reports (TPT plan Task 2; layouts in docs/itr_table_map.md).

`page.get_text()` returns one cell per line: a State name (sometimes on two lines), then its values in column order.
A cell "3996 (95%)" gives the value 3996 and its printed percentage 95; a lone "(95%)" line is the printed percentage
of the value before it; "NA", "---" or a spreadsheet error ("#DIV/0!") is a missing value, and a bare "0%" is a
missing count with its printed percentage. Page headers (printed page number, report title) are dropped
before the pages of one table are joined; a row cut by a page break is completed by the values that follow the next
page's column headers. Rows with a different number of values than the table has columns are flagged and left
missing (never shifted). Several printed rows that map to one canonical State (e.g. Jammu and Kashmir plus Ladakh)
are summed only when every part is complete.

Run:  python -I tools/extract_tables.py   (writes data/extracted/cascade_long.csv)
"""
from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import fitz

from tbtpt import external, units

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "extracted" / "cascade_long.csv"

IDX_A = ("notified_pbct", "visited", "hhc_u5", "avg_u5", "hhc_5p", "avg_5p", "hhc_any", "avg_any", "zero_u5",
         "zero_5p", "zero_any")
IDX_B = ("notified_pbct", "visited", "hhc_any", "avg_any", "hhc_u5", "avg_u5", "hhc_5p", "avg_5p", "zero_u5",
         "zero_5p", "zero_any")
U5 = ("hhc", "screened", "symptomatic", "evaluated", "diagnosed", "treated", "eligible", "initiated")
P5 = ("hhc", "screened", "symptomatic", "evaluated", "diagnosed", "treated", "not_dx", "tbi_tested", "tbi_positive",
      "eligible", "initiated")
ALL = ("hhc", "screened", "symptomatic", "evaluated", "diagnosed", "treated", "tbi_tested", "tbi_positive", "eligible",
       "initiated")
NON_ADDITIVE = {"avg_u5", "avg_5p", "avg_any"}


@dataclass(frozen=True)
class TableSpec:
    edition: str          # raw_manifest name
    year: int             # data year
    table_id: str
    age: str              # index | u5 | 5p | all
    pages: tuple[int, ...]
    fields: tuple[str, ...]


TABLES = (
    TableSpec("itr2022", 2021, "7.1", "index", (132,), IDX_A),
    TableSpec("itr2022", 2021, "7.2", "u5", (133,), U5),
    TableSpec("itr2022", 2021, "7.3", "5p", (134,), P5),
    TableSpec("itr2022", 2021, "7.4", "all", (135,), ALL),
    TableSpec("itr2023", 2022, "7.1", "index", (301, 302), IDX_B),
    TableSpec("itr2023", 2022, "7.2", "u5", (303, 304), U5),
    TableSpec("itr2023", 2022, "7.3", "5p", (305, 306), P5),
    TableSpec("itr2023", 2022, "7.4", "all", (307, 308), ALL),
    TableSpec("itr2024", 2023, "7.1", "index", (280, 281), IDX_A),
    TableSpec("itr2024", 2023, "7.2", "u5", (282, 283), U5),
    TableSpec("itr2024", 2023, "7.3", "5p", (284, 285, 286, 287), P5),
    TableSpec("itr2024", 2023, "7.4", "all", (288, 289, 290), ALL),
)

MISSING = {"NA", "N/A", "-", "--", "---", "—", "–", "#DIV/0!", "#VALUE!", "#REF!"}
_NUM = r"\d[\d,]*(?:\.\d+)?"
_VAL_PCT = re.compile(rf"^({_NUM})\s*\(\s*({_NUM}|NA)\s*%?\s*\)$")
_PCT = re.compile(rf"^\(\s*({_NUM}|NA)\s*%?\s*\)$")
_BARE_PCT = re.compile(rf"^({_NUM})\s*%$")
_VALS = re.compile(rf"^{_NUM}(?:\s+{_NUM})*$")
_HEADER = re.compile(r"(?i)india tb report|tbharega|टीबी")
_TRAIL = re.compile(rf"^(.*?[A-Za-z][^\d]*?)\s+({_NUM}(?:\s+{_NUM})*)$")


def _f(s: str) -> float | None:
    return None if s == "NA" else float(s.replace(",", ""))


def cell(line: str):
    """('vals', [(v, pct), ...]) for a value cell, ('pct', p) for a lone printed percentage, or None for text."""
    s = line.strip()
    if s.replace(" ", "") in MISSING:
        return "vals", [(None, None)]
    m = _VAL_PCT.match(s)
    if m:
        return "vals", [(_f(m.group(1)), _f(m.group(2)))]
    m = _PCT.match(s)
    if m:
        return "pct", _f(m.group(1))
    m = _BARE_PCT.match(s)
    if m:                                   # a percentage printed without its count
        return "vals", [(None, _f(m.group(1)))]
    if _VALS.match(s):
        return "vals", [(_f(t), None) for t in s.split()]
    return None


def clean_page(lines: list[str]) -> list[str]:
    """Drop the running header (report title) and the printed page numbers next to it."""
    ls = [x.strip() for x in lines if x.strip()]
    drop = set()
    for i, x in enumerate(ls):
        if _HEADER.search(x):
            drop.add(i)
            for j in (i - 1, i + 1):
                if 0 <= j < len(ls) and re.fullmatch(r"\d{1,3}", ls[j]):
                    drop.add(j)
    return [x for i, x in enumerate(ls) if i not in drop]


def parse_lines(lines: list[str], n_values: int) -> list[tuple[str, list]]:
    """Group a cell-per-line stream into (canonical State name, [(value, printed_pct), ...]) rows."""
    rows: list[tuple[str, list]] = []
    text_buf: list[str] = []
    cur_name, cur_vals = None, []

    def flush():
        nonlocal cur_name, cur_vals
        if cur_name is not None:
            rows.append((cur_name, cur_vals))
        cur_name, cur_vals = None, []

    def name_from(buf: list[str]) -> str | None:
        for k in range(min(5, len(buf)), 0, -1):
            c = units.canon(" ".join(buf[-k:]))
            if c:
                return c
        return None

    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        c = cell(line)
        if c is None:
            m = _TRAIL.match(line)
            if m and units.canon(m.group(1)) and cell(m.group(2)):
                flush()
                text_buf = []
                cur_name, cur_vals = units.canon(m.group(1)), list(cell(m.group(2))[1])
                continue
            flush()
            text_buf.append(line)
            continue
        kind, payload = c
        if kind == "pct":
            target = cur_vals if cur_name is not None else (rows[-1][1] if rows and not text_buf else None)
            if target and target[-1][1] is None:
                target[-1] = (target[-1][0], payload)
            continue
        if cur_name is None:
            nm = name_from(text_buf)
            text_buf = []
            if nm is None:
                if rows and len(rows[-1][1]) < n_values:      # row cut by a page break
                    rows[-1] = (rows[-1][0], rows[-1][1] + payload)
                continue
            cur_name = nm
        cur_vals.extend(payload)
    flush()
    return rows


def to_records(parsed, fields: tuple[str, ...], year: int, age: str, table_id: str, source: str,
               pages: dict[str, int]) -> list[dict]:
    """Long records; a wrong-length row is missing and flagged; parts of one canonical State are summed."""
    groups: dict[str, list] = {}
    for name, vals in parsed:
        groups.setdefault(name, []).append(vals)
    out = []
    for name, parts in groups.items():
        flag = ""
        if any(len(v) != len(fields) for v in parts):
            flag = "short_row" if any(len(v) < len(fields) for v in parts) else "long_row"
        for i, fld in enumerate(fields):
            if flag:
                val, pct = None, None
            elif len(parts) == 1:
                val, pct = parts[0][i]
            else:
                xs = [p[i][0] for p in parts]
                val = None if fld in NON_ADDITIVE or None in xs else sum(xs)
                pct = None
            out.append({"unit": name, "year": year, "age": age, "measure": fld, "value": val, "printed_pct": pct,
                        "source_file": source, "pdf_page": pages.get(name), "table_id": table_id,
                        "flag": flag or ("merged_rows" if len(parts) > 1 else "")})
    return out


def _table(spec: TableSpec, docs: dict) -> list[dict]:
    if spec.edition not in docs:
        docs[spec.edition] = fitz.open(external.raw_path(spec.edition))
    doc = docs[spec.edition]
    lines, pages = [], {}
    for p in spec.pages:
        page_lines = clean_page(doc[p - 1].get_text().split("\n"))
        for name, _ in parse_lines(page_lines, len(spec.fields)):
            pages.setdefault(name, p)
        lines += page_lines
    parsed = parse_lines(lines, len(spec.fields))
    return to_records(parsed, spec.fields, spec.year, spec.age, spec.table_id, Path(doc.name).name, pages)


def _age_sum_flags(rows: list[dict]) -> None:
    hhc = {(r["unit"], r["year"], r["age"]): r for r in rows if r["measure"] == "hhc"}
    for (u, y, a), r in hhc.items():
        if a != "all" or y == 2021:
            continue
        p, q = hhc.get((u, y, "u5")), hhc.get((u, y, "5p"))
        if p and q and None not in (r["value"], p["value"], q["value"]) and abs(p["value"] + q["value"] - r["value"]) > 1:
            r["flag"] = ";".join(x for x in (r["flag"], "age_sum") if x)


def extract_all() -> list[dict]:
    docs: dict = {}
    rows = [r for spec in TABLES for r in _table(spec, docs)]
    _age_sum_flags(rows)
    return rows


FIELDS = ("unit", "year", "age", "measure", "value", "printed_pct", "source_file", "pdf_page", "table_id", "flag")


def write(rows: list[dict], out: Path = OUT) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r[k] is None else r[k]) for k in FIELDS})
    return len(rows)


if __name__ == "__main__":
    print(f"wrote {write(extract_all())} rows to {OUT.relative_to(ROOT)}")
