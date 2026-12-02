"""Pin the inputs: copy released files from sibling repositories (by tag) into data/external/ with MANIFEST.csv, and
record the SHA-256 of the raw files in data_raw/ (not redistributed) in data/raw_manifest.csv.

Run from the repository root:  python -I tools/pin_external.py
"""
from __future__ import annotations

import csv
import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT.parent
EXT = ROOT / "data" / "external"

# name, repository folder, public repository, tag, path in repository, file name here
RELEASED = [
    ("ntps_units", "tb_priority_tool", "hssling/india-tb-priority-tool", "v1.0.1", "data/extracted/ntps_units.csv",
     "ntps_units.csv"),
    *[(f"{k}_{y}", "tb_child_detection", "hssling/tb-child-detection", "v1.0.0", f"data/extracted/{k}_{y}.csv",
       f"{k}_{y}.csv") for k in ("notif", "paed") for y in (2021, 2022, 2023)],
]

# name, path here, origin
RAW = [
    ("itr2022", "data_raw/itr/TBAnnaulReport2022.pdf", "India TB Report 2022, Central TB Division, MoHFW (tbcindia.mohfw.gov.in)"),
    ("itr2023", "data_raw/itr/ITR2023.pdf", "India TB Report 2023, Central TB Division, MoHFW (tbcindia.mohfw.gov.in)"),
    ("itr2024", "data_raw/itr/ITR2024.pdf", "India TB Report 2024, Central TB Division, MoHFW (tbcindia.mohfw.gov.in)"),
    ("ntps_report", "data_raw/ntps/NTPS_2019_21_report.pdf", "National TB Prevalence Survey in India 2019-2021, ICMR-NIRT"),
]


def git(repo: Path, *args: str, binary: bool = False):
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, check=True)
    return r.stdout if binary else r.stdout.decode().strip()


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> None:
    EXT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, folder, public, tag, rel, here in RELEASED:
        repo = PARENT / folder
        data = git(repo, "show", f"{tag}:{rel}", binary=True)
        commit = git(repo, "rev-parse", f"{tag}^{{commit}}")[:7]
        (EXT / here).write_bytes(data)
        rows.append({"name": name, "path": f"data/external/{here}", "origin": f"{public} {rel}", "version": tag,
                     "commit": commit, "bytes": len(data), "sha256": sha(data)})
    with open(EXT / "MANIFEST.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    raw = []
    for name, rel, origin in RAW:
        data = (ROOT / rel).read_bytes()
        raw.append({"name": name, "path": rel, "origin": origin, "bytes": len(data), "sha256": sha(data)})
    with open(ROOT / "data" / "raw_manifest.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(raw)
    print(f"pinned {len(rows)} released files, {len(raw)} raw files")


if __name__ == "__main__":
    main()
