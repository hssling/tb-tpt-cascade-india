"""Units: ITR State names -> canonical State names (TPT plan Task 1) -> GBD 2023 units.

India TB Report tables list States/UTs; names vary across editions, so canon() maps a printed name to one canonical
name (tables from tb_child_detection's extractor). GBD 2023 reports 31 subnational units (Jammu & Kashmir and Ladakh
combined; five small Union Territories grouped as "Other Union Territories"); to_gbd() maps a canonical name to its GBD
unit and raises KeyError naming any unmapped name. to_unit() maps GBD's own location names (used by gbd.read()).
"""
from __future__ import annotations

import re

NATIONAL = "India"
OTHER_UTS = "Other Union Territories"
JK = "Jammu & Kashmir and Ladakh"

GBD_UNITS: tuple[str, ...] = (
    "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh", "Delhi", "Goa", "Gujarat", "Haryana",
    "Himachal Pradesh", JK, "Jharkhand", "Karnataka", "Kerala", "Madhya Pradesh", "Maharashtra", "Manipur",
    "Meghalaya", "Mizoram", "Nagaland", "Odisha", OTHER_UTS, "Punjab", "Rajasthan", "Sikkim", "Tamil Nadu",
    "Telangana", "Tripura", "Uttar Pradesh", "Uttarakhand", "West Bengal",
)

# name as printed in a source -> GBD unit (identity for GBD's own names)
_ALIASES = {
    "India": NATIONAL,
    "NCT Delhi": "Delhi",
    "Jammu and Kashmir": JK,
    "Jammu & Kashmir": JK,
    "Jammu and Kashmir (incl. Ladakh)": JK,
    "Ladakh": JK,
    "Andaman and Nicobar Islands": OTHER_UTS,
    "Andaman & Nicobar Islands": OTHER_UTS,
    "Chandigarh": OTHER_UTS,
    "Dadra and Nagar Haveli and Daman and Diu": OTHER_UTS,
    "Dadra & Nagar Haveli and Daman & Diu": OTHER_UTS,
    "Dadra and Nagar Haveli": OTHER_UTS,
    "Daman and Diu": OTHER_UTS,
    "Lakshadweep": OTHER_UTS,
    "Puducherry": OTHER_UTS,
}
TABLE: dict[str, str] = {**{u: u for u in GBD_UNITS}, **_ALIASES}



def to_unit(name: str, source: str) -> str:
    """GBD unit of a name as printed in `source`; KeyError naming both if unmapped."""
    try:
        return TABLE[name.strip()]
    except KeyError:
        raise KeyError(f"unit name {name!r} from {source} has no GBD mapping") from None


CANONICAL = {
    "Andaman and Nicobar Islands", "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chandigarh",
    "Chhattisgarh", "Dadra and Nagar Haveli and Daman and Diu", "Delhi", "Goa", "Gujarat", "Haryana",
    "Himachal Pradesh", "Jammu and Kashmir (incl. Ladakh)", "Jharkhand", "Karnataka", "Kerala", "Lakshadweep",
    "Madhya Pradesh", "Maharashtra", "Manipur", "Meghalaya", "Mizoram", "Nagaland", "Odisha", "Puducherry",
    "Punjab", "Rajasthan", "Sikkim", "Tamil Nadu", "Telangana", "Tripura", "Uttar Pradesh", "Uttarakhand",
    "West Bengal", "India",
}
ALIASES = {
    "andaman and nicobar": "Andaman and Nicobar Islands", "andaman and nicobar islands": "Andaman and Nicobar Islands",
    "andaman and nicobar island": "Andaman and Nicobar Islands", "chattisgarh": "Chhattisgarh",
    "dadra and nagar haveli": "Dadra and Nagar Haveli and Daman and Diu",
    "dadar and nagar haveli": "Dadra and Nagar Haveli and Daman and Diu",
    "d and n haveli": "Dadra and Nagar Haveli and Daman and Diu",
    "daman and diu": "Dadra and Nagar Haveli and Daman and Diu",
    "dadra and nagar haveli and daman and diu": "Dadra and Nagar Haveli and Daman and Diu",
    "dnh and dd": "Dadra and Nagar Haveli and Daman and Diu",
    "jammu and kashmir": "Jammu and Kashmir (incl. Ladakh)", "ladakh": "Jammu and Kashmir (incl. Ladakh)",
    "orissa": "Odisha", "odhisa": "Odisha", "pondicherry": "Puducherry", "tamilnadu": "Tamil Nadu", "uttrakhand": "Uttarakhand",
    "nct of delhi": "Delhi", "z india": "India", "zindia": "India", "grand total": "India", "total": "India",
    "all india": "India",
}
_LOOKUP = {re.sub(r"\s+", " ", c.lower()): c for c in CANONICAL}


def norm(name: str) -> str:
    n = name.replace("&", " and ").replace(".", " ").replace("*", " ").replace(" ", " ")
    return re.sub(r"\s+", " ", n).strip().lower()


def canon(name: str) -> str | None:
    k = norm(name)
    return ALIASES.get(k) or _LOOKUP.get(k)


def to_gbd(canonical: str) -> str:
    """GBD unit (or "India") of a canonical State name; KeyError naming it if unmapped."""
    return to_unit(canonical, "canonical State list")
