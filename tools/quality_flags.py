"""Write data/extracted/flags.csv.  Run:  python -I tools/quality_flags.py"""
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tbtpt import quality  # noqa: E402

rows = quality.load_extracted(ROOT / "data" / "extracted" / "cascade_long.csv")
_, flags = quality.apply(rows)
n = quality.write_flags(flags, ROOT / "data" / "extracted" / "flags.csv")
print(f"wrote {n} flags:", dict(Counter(f["rule"] for f in flags)))
