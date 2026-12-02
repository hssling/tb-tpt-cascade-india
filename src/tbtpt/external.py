"""Pinned inputs (TPT plan Task 1).

Each file in data/external/ is a byte copy of a released or committed file; its origin, size and SHA-256 are in
data/external/MANIFEST.csv and the hash is checked on every read. tools/pin_external.py made the copies.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "data" / "external"
MANIFEST = EXT / "MANIFEST.csv"
RAW_MANIFEST = ROOT / "data" / "raw_manifest.csv"


def file_sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest_row(name: str) -> dict:
    with open(MANIFEST, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r["name"] == name:
                return r
    raise KeyError(f"{name!r} is not in {MANIFEST.name}")


def verified_bytes(path: Path, expected: str) -> bytes:
    data = Path(path).read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if got != expected:
        raise ValueError(f"{Path(path).name}: SHA-256 {got} does not match the manifest ({expected})")
    return data


def verified_rows(path: Path, expected: str) -> list[dict]:
    text = verified_bytes(path, expected).decode("utf-8-sig")
    return list(csv.DictReader(text.splitlines()))


def load(name: str) -> list[dict] | dict:
    """Rows (CSV) or the parsed object (JSON) of a pinned input, after the hash check."""
    r = manifest_row(name)
    path = ROOT / r["path"]
    if path.suffix == ".json":
        return json.loads(verified_bytes(path, r["sha256"]).decode("utf-8"))
    return verified_rows(path, r["sha256"])


def raw_path(name: str) -> Path:
    """Path of a data_raw file (not redistributed) after checking its SHA-256 against data/raw_manifest.csv."""
    with open(RAW_MANIFEST, encoding="utf-8", newline="") as f:
        row = next((r for r in csv.DictReader(f) if r["name"] == name), None)
    if row is None:
        raise KeyError(f"{name!r} is not in {RAW_MANIFEST.name}")
    path = ROOT / row["path"]
    verified_bytes(path, row["sha256"])
    return path
