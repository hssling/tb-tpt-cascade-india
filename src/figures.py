"""Figures (600 dpi PNG) from the files written by run_all.py. Static print figures: light surface, thin marks,
recessive axes, categorical hues in a fixed order, a single-hue ramp for probabilities.

Run alone:  python -I src/figures.py [OUTDIR]
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
RAMP = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
DPI = 600
LOG_TICKS = (1, 2, 5, 10, 20, 50, 100)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
                     "axes.axisbelow": True, "svg.hashsalt": "tbtpt", "legend.frameon": False})


def _read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _f(s):
    return float(s) if s not in ("", None, "None") else None


def _save(fig, out: Path, name: str):
    fig.savefig(out / "figures" / name, dpi=DPI, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def fig1(out: Path):
    rows = [r for r in _read(out / "cascade.csv") if r["unit"] == "India" and r["age"] == "all"
            and r["year"] in ("2022", "2023")]
    labels = ["Index patients\nnotified", "Visited", "Contacts\nlisted", "Eligible\nfor TPT", "Started\nTPT"]
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    w = 0.38
    for i, (r, c) in enumerate(zip(sorted(rows, key=lambda r: r["year"]), (BLUE, ORANGE))):
        n = _f(r["notified"])
        vals = [n, n * _f(r["m1"]), n * _f(r["m1"]) * _f(r["m2"]), n * _f(r["m1"]) * _f(r["m2"]) * _f(r["m3"]),
                _f(r["initiated"])]
        xs = [k + (i - 0.5) * (w + 0.02) for k in range(5)]
        ax.bar(xs, [v / 1e6 for v in vals], width=w, color=c, label=r["year"])
        for x, v in zip(xs, vals):
            ax.text(x, v / 1e6, f"{v / 1e6:.2f}", ha="center", va="bottom", fontsize=5.5, color=INK)
    ax.set_xticks(range(5), labels)
    ax.set_ylabel("Millions")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    ax.set_title("Household-contact TPT cascade, India (all ages)", loc="left", color=INK, fontsize=8)
    _save(fig, out, "fig1_national_cascade.png")


def fig2(out: Path, year="2023"):
    rows = sorted([r for r in _read(out / "binding.csv") if r["year"] == year], key=lambda r: r["unit"])
    cols = ["p_m1", "p_m2", "p_m3", "p_m4", "p_none"]
    data = [[_f(r[c]) for c in cols] for r in rows]
    fig, ax = plt.subplots(figsize=(4.2, 0.17 * len(rows) + 1.0))
    im = ax.imshow(data, cmap=RAMP, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(5), ["Visit index\npatients (m1)", "List\ncontacts (m2)", "Assess\neligibility (m3)",
                             "Start\nTPT (m4)", "None\nbelow"], fontsize=6)
    ax.set_yticks(range(len(rows)), [r["unit"] for r in rows], fontsize=6)
    ax.grid(False)
    for i, row in enumerate(data):
        for j, v in enumerate(row):
            if v >= 0.05:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5,
                        color="#ffffff" if v > 0.6 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("Posterior probability of being the binding step", fontsize=6)
    ax.set_title(f"Binding step by State, {year}", loc="left", color=INK, fontsize=8)
    _save(fig, out, "fig2_binding_step.png")


def fig3(out: Path, year="2023"):
    rows = [r for r in _read(out / "averted.csv") if r["scenario"] == "initiation_90" and r["year"] == year
            and r["unit"] not in ("All States", "India")]
    rows.sort(key=lambda r: _f(r["cases_med"]))
    fig, ax = plt.subplots(figsize=(4.6, 0.17 * len(rows) + 0.9))
    y = range(len(rows))
    med = [_f(r["cases_med"]) for r in rows]
    ax.errorbar(med, y, xerr=[[m - _f(r["cases_lo"]) for m, r in zip(med, rows)],
                              [_f(r["cases_hi"]) - m for m, r in zip(med, rows)]],
                fmt="o", ms=3, color=BLUE, ecolor=BLUE, elinewidth=1, capsize=0)
    ax.set_yticks(list(y), [r["unit"] for r in rows], fontsize=6)
    ax.set_xscale("symlog", linthresh=1)
    ticks = (0, 1, 10, 100, 1000, 10000)
    ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(left=0)
    ax.set_xlabel("TB cases averted over 2 years if 90% of eligible contacts\nstarted TPT (median and 95% interval)")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Cases averted by closing the initiation gap, {year}", loc="left", color=INK, fontsize=8)
    _save(fig, out, "fig3_averted.png")


def fig4(out: Path, year="2023"):
    rows = [r for r in _read(out / "yield.csv") if r["year"] == year]
    rows.sort(key=lambda r: _f(r["E1_med"]))
    fig, ax = plt.subplots(figsize=(4.6, 0.17 * len(rows) + 0.9))
    for k, c, lab, mk in (("E1", BLUE, "Expected from evidence (E1)", "o"),
                          ("E2", AQUA, "Reachable without chest X-ray (E2)", "s"),
                          ("observed", ORANGE, "Observed (TB diagnosed / screened)", "D")):
        ax.scatter([_f(r[f"{k}_med"]) * 1000 for r in rows], range(len(rows)), s=10, color=c, marker=mk, label=lab,
                   edgecolors="#ffffff", linewidths=0.5, zorder=3)
    ax.set_yticks(range(len(rows)), [r["unit"] + (" *" if r["label"] == "model-scaled" else "") for r in rows],
                  fontsize=6)
    ax.set_xscale("log")
    ax.set_xticks(LOG_TICKS, [f"{t:g}" for t in LOG_TICKS])
    ax.minorticks_off()
    ax.set_xlabel("TB per 1000 contacts screened (medians; * prevalence model-scaled)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06 - 0.6 / len(rows)), fontsize=6, ncol=1)
    ax.set_title(f"Contact-screening yield against expectation, {year}", loc="left", color=INK, fontsize=8)
    _save(fig, out, "fig4_yield.png")


def fig5(out: Path):
    rows = [r for r in _read(out / "panel.csv") if _f(r["d_child_share"]) is not None]
    res = json.loads((out / "results.json").read_text(encoding="utf-8"))["d3"]
    x = [_f(r["d_u5_coverage"]) for r in rows]
    y = [_f(r["d_child_share"]) for r in rows]
    p, e, mde = res["primary"], res["expected_slope"]["med"], res["mde"]
    mx, my = sum(x) / len(x), sum(y) / len(y)
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    xs = [min(x), max(x)]
    ax.fill_between(xs, [my + (-mde) * (v - mx) for v in xs], [my + mde * (v - mx) for v in xs], color=GRID,
                    label=f"Slopes within ±MDE ({mde:.4f})", linewidth=0)
    ax.scatter(x, y, s=12, color=BLUE, edgecolors="#ffffff", linewidths=0.5, zorder=3, label="States")
    ax.plot(xs, [p["intercept"] + p["slope"] * v for v in xs], color=BLUE, linewidth=2,
            label=f"Fitted slope {p['slope']:.4f} ({p['lo']:.4f} to {p['hi']:.4f})")
    ax.plot(xs, [my + e * (v - mx) for v in xs], color=ORANGE, linewidth=2, linestyle="--",
            label=f"Expected slope if TPT effect were visible ({e:.4f})")
    ax.axhline(0, color=INK2, linewidth=0.5)
    ax.set_xlabel("Change in under-5 TPT coverage, 2021 to 2022")
    ax.set_ylabel("Change in child share of notifications, 2022 to 2023")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=5.5, ncol=2)
    ax.set_title("Pre-registered ecological test (D3)", loc="left", color=INK, fontsize=8)
    _save(fig, out, "fig5_d3.png")


def make_figures(out: Path):
    (out / "figures").mkdir(parents=True, exist_ok=True)
    for f in (fig1, fig2, fig3, fig4, fig5):
        f(out)


if __name__ == "__main__":
    make_figures(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs")
