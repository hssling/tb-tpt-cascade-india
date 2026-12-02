"""Mutation check: each mutant changes one rule of the analysis and must be caught ("killed") by the test suite.

Each mutant replaces one exact fragment of a source file, runs the named test file(s), and restores the file. The
check fails if a fragment is not found exactly once or if any mutant survives.
Run:  python -I verification/mutate.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BS = chr(92)  # backslash, kept out of the literals below

MUTANTS = [  # (name, file, original fragment, mutated fragment, tests)
    ("binding picks the smallest shortfall", "src/tbtpt/cascade.py",
     "bench[k] / m[k] > ratio", "bench[k] / m[k] < ratio", "tests/test_cascade.py"),
    ("completion factor dropped", "src/tbtpt/averted.py",
     "return extra * prog * (1 - rr) * completion", "return extra * prog * (1 - rr)", "tests/test_averted.py"),
    ("extra starts may be negative", "src/tbtpt/averted.py",
     "np.maximum(0.0, target - m4) * eligible", "(target - m4) * eligible", "tests/test_averted.py"),
    ("E2 divides by the symptom share", "src/tbtpt/yieldcal.py",
     "e2 = e1 * share", "e2 = e1 / share", "tests/test_yieldcal.py"),
    ("impossible cells kept", "src/tbtpt/quality.py",
     'if den is not None and r["value"] > den:', "if False:", "tests/test_quality.py"),
    ("printed percentages never checked", "src/tbtpt/quality.py",
     "PCT_TOL = 1.0", "PCT_TOL = 1000.0", "tests/test_quality.py"),
    ("plan gate sensitive to line endings", "src/run_all.py",
     f'Path(plan).read_bytes().replace(b"{BS}r{BS}n", b"{BS}n")', "Path(plan).read_bytes()", "tests/test_gate.py"),
    ("exposure years shifted", "src/tbtpt/mde.py",
     "EXPOSURE_YEARS = (2021, 2022)", "EXPOSURE_YEARS = (2022, 2023)", "tests/test_mde.py"),
    ("binding probability uses argmin", "src/tbtpt/model.py",
     "best = np.argmax(mats, axis=0)", "best = np.argmin(mats, axis=0)", "tests/test_model.py::test_binding_probs_sum_to_one"),
    ("fractional rank without the half-weight", "src/tbtpt/equity.py",
     "R = (np.cumsum(w) - w / 2) / W", "R = np.cumsum(w) / W", "tests/test_equity.py"),
    ("negative control uses all notifications", "src/tbtpt/panel.py",
     '"adult_rate": (tot - ch) / (tot / rate', '"adult_rate": tot / (tot / rate', "tests/test_panel.py"),
    ("negative-control sign ignored", "src/tbtpt/panel.py",
     'same = (negative["lo"] > 0 and lo > 0) or (negative["hi"] < 0 and hi < 0)',
     'same = negative["lo"] > 0 or negative["hi"] < 0', "tests/test_panel.py"),
    ("shared GBD unit not apportioned", "src/tbtpt/averted.py",
     '"incidence": inc * share', '"incidence": inc', "tests/test_averted.py"),
    ("lognormal spread not scaled to 95% bounds", "src/tbtpt/averted.py",
     "(math.log(hi) - math.log(lo)) / (2 * Z), n))", "(math.log(hi) - math.log(lo)) / 2, n))",
     "tests/test_averted.py"),
    ("expected slope not per year", "src/tbtpt/averted.py",
     'e * d["prog_u5_2y"] / 2 *', 'e * d["prog_u5_2y"] *', "tests/test_averted.py"),
    ("Ladakh alias dropped", "src/tbtpt/units.py",
     '"Ladakh": JK,', "", "tests/test_units.py"),
    ("State-year deviation switched off", "src/tbtpt/model.py",
     "+ tau ** 2 * jnp.eye(n_years)", "+ 1e-6 * jnp.eye(n_years)",
     "tests/test_model.py::test_cell_effect_fits_divergent_trajectories"),
]


def run(name, rel, old, new, tests) -> bool:
    path = ROOT / rel
    src = path.read_bytes()
    text = src.decode("utf-8")
    if text.count(old) != 1:
        raise SystemExit(f"{name}: fragment found {text.count(old)} times in {rel}")
    try:
        path.write_bytes(text.replace(old, new).encode("utf-8"))
        r = subprocess.run([sys.executable, "-I", "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
                            *tests.split()], cwd=ROOT, capture_output=True, text=True)
    finally:
        path.write_bytes(src)
    return r.returncode != 0


def main():
    results = [(m[0], run(*m)) for m in MUTANTS]
    for name, killed in results:
        print(f"{'killed  ' if killed else 'SURVIVED'}  {name}")
    alive = [n for n, k in results if not k]
    print(f"{len(results) - len(alive)}/{len(results)} mutants killed")
    if alive:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
