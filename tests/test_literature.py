from tbtpt import literature

KEYS = ("contact_prev_ratio", "ntps_prev_national", "ntps_symptom_share", "prog_u5_2y", "prog_5p_2y", "tpt_rr",
        "tpt_completion", "target_initiation")


def test_all_keys_present():
    assert set(KEYS) <= set(literature.keys())


def test_bounds_ordered():
    for k in KEYS:
        x = literature.get(k)
        assert x["low"] <= x["value"] <= x["high"], k
        assert x["distribution"] in ("lognormal", "beta", "fixed"), k
        if x["distribution"] == "beta":
            assert 0 < x["low"] and x["high"] < 1, k


def test_every_row_has_source_and_quote():
    for k in KEYS:
        x = literature.get(k)
        assert x["source"] and x["quote_or_table"] and x["verified_on"], k


def test_unknown_key_raises():
    import pytest
    with pytest.raises(KeyError, match="nope"):
        literature.get("nope")
