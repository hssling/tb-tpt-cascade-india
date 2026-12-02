"""Write data/extracted/cascade_long.csv from the pinned India TB Report PDFs.  Run:  python -I tools/extract_tables.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tbtpt import extract  # noqa: E402

print(f"wrote {extract.write(extract.extract_all())} rows to data/extracted/cascade_long.csv")
