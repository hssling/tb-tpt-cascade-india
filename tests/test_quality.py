from tbtpt import quality


def r(measure, value, pct=None, unit="Manipur", year=2023, age="all", flag=""):
    return {"unit": unit, "year": year, "age": age, "measure": measure, "value": value, "printed_pct": pct,
            "flag": flag}


def test_impossible_cell_missing():
    rows = [r("eligible", 6.5), r("initiated", 13.0, 200.0)]
    primary, flags = quality.apply(rows)
    got = {x["measure"]: x["value"] for x in primary}
    assert got == {"eligible": 6.5, "initiated": None}
    assert [(f["measure"], f["rule"]) for f in flags] == [("initiated", "impossible")]


def test_pct_mismatch_kept():
    rows = [r("eligible", 100.0), r("initiated", 30.0, 45.0)]
    primary, flags = quality.apply(rows)
    assert {x["measure"]: x["value"] for x in primary}["initiated"] == 30.0
    assert [(f["measure"], f["rule"]) for f in flags] == [("initiated", "pct_mismatch")]


def test_pct_rounding_tolerated():
    _, flags = quality.apply([r("eligible", 3.0), r("initiated", 2.0, 67.0)])
    assert flags == []


def test_na_missing():
    primary, flags = quality.apply([r("hhc", None)])
    assert primary[0]["value"] is None
    assert [f["rule"] for f in flags] == ["na"]


def test_extraction_flags_carried():
    _, flags = quality.apply([r("hhc", None, flag="short_row"), r("hhc", 5.0, unit="Goa", flag="age_sum")])
    assert sorted(f["rule"] for f in flags) == ["age_sum", "short_row"]


def test_merged_rows_not_a_quality_flag():
    assert quality.apply([r("hhc", 5.0, flag="merged_rows")])[1] == []


def test_structural_na_not_sensitive():
    _, flags = quality.apply([r("diagnosed", 0.0), r("treated", None)])
    assert [f["rule"] for f in flags] == ["na_structural"]
    assert quality.drop_flagged_state_years([r("hhc", 3.0)], flags) != []


def test_diagnosed_na_structural_when_none_evaluated():
    _, flags = quality.apply([r("screened", 50.0), r("evaluated", 0.0), r("diagnosed", None)])
    assert [f["rule"] for f in flags] == ["na_structural"]


def test_column_pct_pattern_collapsed():
    rows = []
    for i in range(6):
        u = f"S{i}"
        rows += [r("hhc", 100.0, unit=u), r("screened", 90.0, 80.0 if i < 4 else 90.0, unit=u)]
    _, flags = quality.apply(rows)
    assert [(f["unit"], f["rule"]) for f in flags] == [("ALL", "column_pct_pattern")]
    assert quality.drop_flagged_state_years(rows, flags) == rows


def test_drop_flagged_state_years():
    rows = [r("eligible", 6.5), r("initiated", 13.0), r("hhc", 9.0, unit="Goa")]
    primary, flags = quality.apply(rows)
    kept = quality.drop_flagged_state_years(primary, flags)
    assert {(x["unit"], x["measure"]) for x in kept} == {("Goa", "hhc")}


def test_load_extracted_types(tmp_path):
    p = tmp_path / "c.csv"
    p.write_text("unit,year,age,measure,value,printed_pct,source_file,pdf_page,table_id,flag\n"
                 "Goa,2022,u5,hhc,47.0,,x.pdf,303,7.2,\nGoa,2022,u5,screened,,95,x.pdf,303,7.2,\n", encoding="utf-8")
    rows = quality.load_extracted(p)
    assert rows[0]["year"] == 2022 and rows[0]["value"] == 47.0 and rows[0]["printed_pct"] is None
    assert rows[1]["value"] is None and rows[1]["printed_pct"] == 95.0


def test_merged_average_blank_not_flagged():
    assert quality.apply([r("avg_u5", None, age="index", flag="merged_rows")])[1] == []
