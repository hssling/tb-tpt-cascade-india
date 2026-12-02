import pytest

from tbtpt import mde


def test_slope_known_value():
    assert mde.slope(0.1, 0.02, 32) == pytest.approx((1.959964 + 0.841621) * 0.02 / (0.1 * 30 ** 0.5), rel=1e-6)


def test_slope_needs_three_units():
    with pytest.raises(ValueError):
        mde.slope(0.1, 0.02, 2)


def test_exposure_changes_from_primary_rows():
    rows = [{"unit": "Goa", "year": y, "age": "u5", "measure": m, "value": v}
            for y, m, v in [(2021, "eligible", 10.0), (2021, "initiated", 5.0), (2022, "eligible", 20.0),
                            (2022, "initiated", 16.0)]]
    rows.append({"unit": "India", "year": 2021, "age": "u5", "measure": "eligible", "value": 1.0})
    assert mde.exposure_changes(rows) == {"Goa": pytest.approx(0.3)}


def test_outcome_changes_child_share():
    notif = {2022: {"Goa": {"notif_total": "100"}}, 2023: {"Goa": {"notif_total": "200"}}}
    paed = {2022: {"Goa": {"child_total": "5"}}, 2023: {"Goa": {"child_total": "20"}}}
    assert mde.outcome_changes(notif, paed) == {"Goa": pytest.approx(0.05)}
