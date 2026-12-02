from collections import defaultdict

import pytest

from tbtpt import extract


def test_split_row_not_shifted():
    rows = extract.parse_lines(["Dadra and Nagar Haveli", "and Daman and Diu", "1396", "1395", "(100%)", "NA"], 3)
    assert rows == [("Dadra and Nagar Haveli and Daman and Diu", [(1396.0, None), (1395.0, 100.0), (None, None)])]


def test_printed_pct_kept_separately():
    rows = extract.parse_lines(["Andhra Pradesh", "4186", "3996 (95%)", "11 (1.3%)"], 3)
    assert rows == [("Andhra Pradesh", [(4186.0, None), (3996.0, 95.0), (11.0, 1.3)])]


def test_excel_error_and_bare_pct_are_missing():
    rows = extract.parse_lines(["Goa", "47.0", "#DIV/0!", "0%"], 3)
    assert rows == [("Goa", [(47.0, None), (None, None), (None, 0.0)])]


def test_page_header_numbers_dropped():
    lines = extract.clean_page(["272", "INDIA TB REPORT 2023", "State/UTs", "Bihar", "5", "6"])
    assert "272" not in lines
    assert extract.parse_lines(lines, 2) == [("Bihar", [(5.0, None), (6.0, None)])]


def test_short_row_flagged_missing():
    recs = extract.to_records([("Bihar", [(5.0, None)])], ("a", "b"), year=2022, age="u5", table_id="7.2",
                              source="x.pdf", pages={"Bihar": 1})
    assert {r["measure"]: (r["value"], r["flag"]) for r in recs} == {"a": (None, "short_row"), "b": (None, "short_row")}


@pytest.fixture(scope="module")
def rows():
    return extract.extract_all()


def _get(rows, unit, year, age, measure):
    hit = [r for r in rows if (r["unit"], r["year"], r["age"], r["measure"]) == (unit, year, age, measure)]
    assert len(hit) == 1, (unit, year, age, measure, len(hit))
    return hit[0]["value"]


def test_india_2023_all_contacts(rows):
    assert _get(rows, "India", 2023, "all", "hhc") == 3676669
    assert _get(rows, "India", 2023, "all", "eligible") == 3603504
    assert _get(rows, "India", 2023, "all", "initiated") == 1027471
    assert _get(rows, "India", 2022, "index", "notified_pbct") == 957855
    assert _get(rows, "India", 2021, "u5", "hhc") == 138415


def test_every_table_has_all_units(rows):
    seen = defaultdict(set)
    for r in rows:
        seen[(r["year"], r["age"])].add(r["unit"])
    assert len(seen) == 12
    for k, u in seen.items():
        assert "India" in u and len(u) >= 34, (k, len(u))


def test_state_sum_matches_india(rows):
    tot = defaultdict(float)
    nat = {}
    for r in rows:
        if r["measure"] in ("hhc", "notified_pbct") and r["value"] is not None:
            k = (r["year"], r["age"], r["measure"])
            if r["unit"] == "India":
                nat[k] = r["value"]
            else:
                tot[k] += r["value"]
    for k, v in nat.items():
        assert abs(tot[k] / v - 1) <= 0.005, (k, tot[k], v)


def test_u5_plus_5p_equals_all(rows):
    v = {(r["unit"], r["year"], r["age"]): r["value"] for r in rows if r["measure"] == "hhc"}
    bad = [(u, y) for (u, y, a), x in v.items() if a == "all" and y in (2022, 2023)
           and None not in (x, v.get((u, y, "u5")), v.get((u, y, "5p")))
           and abs(v[(u, y, "u5")] + v[(u, y, "5p")] - x) > 1]
    flagged = {(r["unit"], r["year"]) for r in rows if r["flag"] == "age_sum"}
    assert set(bad) <= flagged
