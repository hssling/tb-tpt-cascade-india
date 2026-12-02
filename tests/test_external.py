import csv

import pytest

from tbtpt import external


def test_hash_mismatch_raises(tmp_path):
    p = tmp_path / "x.csv"
    p.write_bytes(b"a,b\n1,2\n")
    good = external.file_sha(p)
    assert external.verified_rows(p, good) == [{"a": "1", "b": "2"}]
    p.write_bytes(b"a,b\n1,3\n")
    with pytest.raises(ValueError, match="does not match"):
        external.verified_rows(p, good)


def test_every_manifest_row_verifies():
    with open(external.MANIFEST, encoding="utf-8", newline="") as f:
        names = [r["name"] for r in csv.DictReader(f)]
    assert {"ntps_units", "notif_2021", "notif_2022", "notif_2023"} <= set(names)
    for n in names:
        assert external.load(n)
    with open(external.RAW_MANIFEST, encoding="utf-8", newline="") as f:
        raw = [r["name"] for r in csv.DictReader(f)]
    assert {"itr2022", "itr2023", "itr2024", "ntps_report"} <= set(raw)
    for n in raw:
        assert external.raw_path(n).exists()


def test_raw_path_refuses_changed_file(tmp_path, monkeypatch):
    p = tmp_path / "f.pdf"
    p.write_bytes(b"one")
    m = tmp_path / "raw_manifest.csv"
    m.write_text(f"name,path,origin,bytes,sha256\nf,{p.as_posix()},x,3,{external.file_sha(p)}\n", encoding="utf-8")
    monkeypatch.setattr(external, "RAW_MANIFEST", m)
    monkeypatch.setattr(external, "ROOT", tmp_path)
    assert external.raw_path("f") == p
    p.write_bytes(b"two")
    with pytest.raises(ValueError, match="does not match"):
        external.raw_path("f")
