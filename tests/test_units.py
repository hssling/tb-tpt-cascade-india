import pytest

from tbtpt import units


def test_aliases_cover_all_editions():
    for n in ["ANDAMAN & NICOBAR ISLANDS", "Andaman and Nicobar Islands", "Dadra and Nagar Haveli and Daman and Diu",
              "Jammu and Kashmir", "Ladakh", "Orissa", "Chattisgarh", "INDIA"]:
        assert units.canon(n) is not None, n
    assert units.to_gbd(units.canon("Ladakh")) == "Jammu & Kashmir and Ladakh"
    assert units.to_gbd(units.canon("Lakshadweep")) == "Other Union Territories"
    assert units.to_gbd(units.canon("INDIA")) == "India"


def test_every_canonical_state_maps_to_gbd():
    for c in units.CANONICAL:
        assert units.to_gbd(c) in (*units.GBD_UNITS, units.NATIONAL)


def test_unknown_name_raises():
    with pytest.raises(KeyError, match="Atlantis"):
        units.to_gbd("Atlantis")
    assert units.canon("Atlantis") is None


def test_gbd_style_ladakh_maps_to_combined_unit():
    assert units.to_unit("Ladakh", "test") == "Jammu & Kashmir and Ladakh"
