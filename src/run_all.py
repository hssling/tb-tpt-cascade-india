"""Run the pre-specified analysis (ANALYSIS_PLAN.md v1.0). Refuses to run if the plan's fingerprint changed.

Run:  python -I src/run_all.py [--fast] [--out DIR]
Sections, in plan order: gate -> extraction checks -> quality -> steps/decomposition -> model (diagnostics, PPC;
stops if max R-hat > 1.01 or min ESS < 400 in a full run) -> averted + D2 -> yield -> equity -> D3 -> sensitivity ->
outputs and figures. --fast (2 x 300 x 300 draws, 1000 Monte Carlo draws, 199 bootstraps) is for checking the code;
its outputs go to outputs_fast/ unless --out is given.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
PLAN = ROOT / "ANALYSIS_PLAN.md"
SEED = 20261202


def check_plan(plan: Path) -> str:
    got = hashlib.sha256(Path(plan).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    want = (ROOT / "ANALYSIS_PLAN.sha256").read_text(encoding="utf-8").split()[0]
    if got != want:
        raise SystemExit(f"{plan}: SHA-256 {got} does not match ANALYSIS_PLAN.sha256 ({want})")
    return got


def check_amendments(folder: Path = ROOT) -> dict[str, str]:
    """Every ANALYSIS_PLAN_AMENDMENT_*.md must match its .sha256 (LF-normalised); returns {file: sha}."""
    out = {}
    for a in sorted(Path(folder).glob("ANALYSIS_PLAN_AMENDMENT_*.md")):
        f = a.with_suffix(".sha256")
        if not f.exists():
            raise SystemExit(f"{a.name}: no fingerprint file {f.name}")
        got = hashlib.sha256(a.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        want = f.read_text(encoding="utf-8").split()[0]
        if got != want:
            raise SystemExit(f"{a.name}: SHA-256 {got} does not match {f.name} ({want})")
        out[a.name] = got
    return out


EXTRACTED = ROOT / "data" / "extracted" / "cascade_long.csv"
CFG = {"full": dict(chains=4, warmup=1000, draws=1000, mc=10_000, boot=9999),
       "fast": dict(chains=2, warmup=300, draws=300, mc=1000, boot=199)}
RHAT_MAX, ESS_MIN = 1.01, 400
Q1_YEARS = (2022, 2023)
BINOMIAL = {  # step: (age, numerator, age, denominator, years)
    "m1": ("index", "visited", "index", "notified_pbct", Q1_YEARS),
    "m3": ("all", "eligible", "all", "hhc", Q1_YEARS),
    "m4": ("all", "initiated", "all", "eligible", Q1_YEARS),
    "screen": ("all", "screened", "all", "hhc", Q1_YEARS),
    "yield": ("all", "diagnosed", "all", "screened", Q1_YEARS),
    "m4_u5": ("u5", "initiated", "u5", "eligible", (2021, 2022, 2023)),
    "m4_5p": ("5p", "initiated", "5p", "eligible", Q1_YEARS),
}
STEP_COLS = ("m1", "m2", "m3", "m4", "screen", "yield")


# ---------------------------------------------------------------- helpers
def _index(rows):
    return {(r["unit"], r["year"], r["age"], r["measure"]): r["value"] for r in rows}


def binomial_data(rows, step):
    a_num, num, a_den, den, years = BINOMIAL[step]
    v = _index(rows)
    out = []
    for u in sorted({r["unit"] for r in rows if r["unit"] != "India"}):
        for y in years:
            yv, nv = v.get((u, y, a_num, num)), v.get((u, y, a_den, den))
            if yv is not None and nv is not None and yv > nv:
                raise SystemExit(f"{step} {u} {y}: {num} {yv} > {den} {nv} after the quality rules")
            out.append({"unit": u, "year": y, "y": yv, "n": nv})
    return out


def poisson_data(rows):
    v = _index(rows)
    return [{"unit": u, "year": y, "y": v.get((u, y, "all", "hhc")), "offset": v.get((u, y, "index", "visited"))}
            for u in sorted({r["unit"] for r in rows if r["unit"] != "India"}) for y in Q1_YEARS]


def fit_all(rows, cfg, steps=None, cell_effect=True):
    """Cascade models; cell_effect=True is Amendment 1 (primary), False the original form (plan v1.0)."""
    from tbtpt import model
    kw = dict(seed=SEED, chains=cfg["chains"], warmup=cfg["warmup"], draws=cfg["draws"], cell_effect=cell_effect)
    fits, diag = {}, {}
    for step in steps or (*BINOMIAL, "m2"):
        if step == "m2":
            data = poisson_data(rows)
            fits[step] = model.fit_poisson(data, years=Q1_YEARS, **kw)
            ppc = model.ppc_poisson(fits[step], data, SEED)
        else:
            data = binomial_data(rows, step)
            fits[step] = model.fit_binomial(data, years=BINOMIAL[step][4], **kw)
            ppc = model.ppc(fits[step], data, SEED)
        diag[step] = {**fits[step]["diag"], "ppc_share_in_95pi": ppc,
                      "n_obs": sum(1 for d in data if d["y"] is not None and (d.get("n") or d.get("offset")))}
        print(f"  {step}: R-hat {diag[step]['max_rhat']:.4f}, ESS {diag[step]['min_ess']:.0f}, PPC {ppc:.3f}",
              flush=True)
    return fits, diag


def draws_of(fit):
    return fit["p"] if "p" in fit else fit["rate"]


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        raise SystemExit(f"nothing to write to {path.name}")
    fields = list(rows[0])
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def flat(prefix, summ):
    return {f"{prefix}_{k}": v for k, v in (summ or {}).items()} if summ else \
        {f"{prefix}_{k}": None for k in ("lo", "med", "hi")}


# ---------------------------------------------------------------- analysis
def analyse(cfg, out: Path):
    import numpy as np

    from figures import make_figures
    from tbtpt import averted, cascade, equity, external, gbd, model, panel, quality, units, yieldcal

    res = {"plan_sha256": check_plan(PLAN), "amendments": check_amendments(), "mode": cfg["name"], "seed": SEED,
           "draws": {k: cfg[k] for k in ("chains", "warmup", "draws", "mc", "boot")}}
    print("gate ok", flush=True)

    # extraction checks and quality
    raw = quality.load_extracted(EXTRACTED)
    rows, flags = quality.apply(raw)
    v = _index(rows)
    checks = {}
    for y in (2021, 2022, 2023):
        for age in ("u5", "5p", "all"):
            for m in ("eligible", "initiated"):
                nat = v.get(("India", y, age, m))
                sub = [x for (u, yy, a, mm), x in v.items() if (yy, a, mm) == (y, age, m) and u != "India"
                       and x is not None]
                if nat:
                    checks[f"{y}_{age}_{m}"] = {"india": nat, "states_sum": sum(sub), "ratio": sum(sub) / nat}
    res["extraction_checks"] = checks
    rule_n = {}
    for f in flags:
        rule_n[f["rule"]] = rule_n.get(f["rule"], 0) + 1
    res["flags"] = rule_n
    write_csv(out / "flags_summary.csv", [{"rule": k, "n": rule_n[k]} for k in sorted(rule_n)])
    s1_rows = quality.drop_flagged_state_years(rows, flags)
    res["s1_state_years_dropped"] = len({(r["unit"], r["year"]) for r in rows}) - \
        len({(r["unit"], r["year"]) for r in s1_rows})

    # descriptive cascade, benchmarks, observed binding step and decomposition
    casc, bench, bench_s2, dec, bind_obs = [], {}, {}, [], {}
    for y in (2021, 2022, 2023):
        for age in ("all", "u5", "5p"):
            for u, m in sorted(cascade.steps(rows, y, age).items()):
                prod = None if any(m.get(k) is None for k in cascade.STEPS) else float(np.prod(
                    [m[k] for k in cascade.STEPS]))
                casc.append({"unit": u, "year": y, "age": age, **{k: m.get(k) for k in STEP_COLS},
                             "notified": m["notified"], "initiated": m["initiated"], "starts_per_index": prod})
    write_csv(out / "cascade.csv", casc)
    for y in Q1_YEARS:
        st = cascade.steps(rows, y)
        bench[y], bench_s2[y] = cascade.benchmarks(st), cascade.benchmarks(st, target=None)
        for u, m in sorted(st.items()):
            dec.append({"unit": u, "year": y, **cascade.decompose(m, bench[y])})
            bind_obs[(u, y)] = (cascade.binding(m, bench[y]), cascade.binding(m, bench_s2[y]))
    res["benchmarks"] = {str(y): bench[y] for y in Q1_YEARS}
    res["benchmarks_s2"] = {str(y): bench_s2[y] for y in Q1_YEARS}
    write_csv(out / "decomposition.csv", dec)
    nat = {y: cascade.steps(rows, y)["India"] for y in (2021, 2022, 2023)}
    res["national"] = {str(y): {k: nat[y].get(k) for k in (*STEP_COLS, "notified", "initiated")} for y in nat}
    res["binding_counts"] = {str(y): {} for y in Q1_YEARS}
    for (u, y), (b, _) in bind_obs.items():
        if u != "India":
            res["binding_counts"][str(y)][str(b)] = res["binding_counts"][str(y)].get(str(b), 0) + 1

    # model
    print("model (Amendment 1, primary)", flush=True)
    fits, diag = fit_all(rows, cfg)
    res["diagnostics"] = diag
    write_csv(out / "diagnostics.csv", [{"step": k, **d} for k, d in diag.items()])
    worst = max(d["max_rhat"] for d in diag.values()), min(d["min_ess"] for d in diag.values())
    res["convergence"] = {"max_rhat": worst[0], "min_ess": worst[1], "rule": f"R-hat <= {RHAT_MAX}, ESS >= {ESS_MIN}",
                          "met": worst[0] <= RHAT_MAX and worst[1] >= ESS_MIN}
    if cfg["name"] == "full" and not res["convergence"]["met"]:
        raise SystemExit(f"convergence rule not met: max R-hat {worst[0]:.4f}, min ESS {worst[1]:.0f}")
    bind_rows = []
    for y in Q1_YEARS:
        d = {k: {key: arr for key, arr in draws_of(fits[k]).items() if key[1] == y} for k in cascade.STEPS}
        for (u, _), p in sorted(model.binding_probs(d, bench[y]).items()):
            post = {k: draws_of(fits[k])[(u, y)] for k in cascade.STEPS}
            bind_rows.append({"unit": u, "year": y, "binding_observed": bind_obs.get((u, y), (None,))[0],
                              "binding_observed_s2": bind_obs.get((u, y), (None, None))[1],
                              **{f"p_{k}": p[k] for k in (*cascade.STEPS, "none")},
                              **{f"{k}_post_med": float(np.median(post[k])) for k in cascade.STEPS}})
    write_csv(out / "binding.csv", bind_rows)

    # GBD burden and population
    g = gbd.read(sorted((ROOT / "data_raw" / "gbd").glob("*.zip")))
    inc, dth = gbd.total_tb(g, measure="Incidence"), gbd.total_tb(g, measure="Deaths")
    rate = {k: v_[0] for k, v_ in gbd.total_tb(g, measure="Incidence", metric="Rate").items()}
    notif = {y: {r["state"]: r for r in external.load(f"notif_{y}")} for y in (2021, 2022, 2023)}
    paed = {y: {r["state"]: r for r in external.load(f"paed_{y}")} for y in (2021, 2022, 2023)}
    pop, pop_src = averted.populations({y: list(notif[y].values()) for y in notif}, gbd.population(g))
    res["population_sources"] = {str(y): {s: src for s, src in d.items() if src != "notifications/rate"}
                                 for y, d in pop_src.items()}
    burden = {y: averted.state_burden(inc, dth, pop[y], y) for y in Q1_YEARS}

    # averted burden and D2
    print("averted, D2", flush=True)
    m4age = {"u5": fits["m4_u5"]["p"], "5p": fits["m4_5p"]["p"]}
    av_rows, res["averted"] = [], {}

    def add_av(tag, year, out_):
        for u, d in out_.items():
            av_rows.append({"scenario": tag, "year": year, "unit": u, **flat("extra_starts", d["extra_starts"]),
                            **flat("cases", d["cases"]), **flat("deaths", d["deaths"])})
        if averted.TOTAL in out_:
            res["averted"][f"{tag}_{year}"] = {k: out_[averted.TOTAL][k] for k in ("extra_starts", "cases", "deaths")}

    for y in Q1_YEARS:
        add_av("initiation_90", y, averted.by_state(m4age, rows, y, n=cfg["mc"], seed=SEED, burden=burden[y]))
    steps_d = {k: draws_of(fits[k]) for k in ("m1", "m2", "m3")}
    bs = averted.benchmark_scenario(steps_d, m4age, rows, 2023, bench[2023], n=cfg["mc"], seed=SEED,
                                    burden=burden[2023])
    for u, d in bs.items():
        av_rows.append({"scenario": "all_steps_benchmark", "year": 2023, "unit": u,
                        **flat("extra_starts", d["extra_starts"]), **flat("cases", d["cases"]),
                        **flat("deaths", d["deaths"])})
    missing = sorted(u for u, d in bs.items() if d["deaths"] is None and u != averted.TOTAL)
    if missing:
        raise SystemExit(f"no GBD burden for {missing}")
    res["averted"]["all_steps_benchmark_2023"] = {k: bs[averted.TOTAL][k] for k in ("extra_starts", "cases", "deaths")}
    lit_lo_hi = {k: averted.literature.get(k) for k in ("prog_5p_2y",)}
    s4 = {"prog_u5_upper_0.0304": {"prog_u5_2y": 0.0304},
          "prog_5p_low": {"prog_5p_2y": lit_lo_hi["prog_5p_2y"]["low"]},
          "prog_5p_high": {"prog_5p_2y": lit_lo_hi["prog_5p_2y"]["high"]}}
    res["s4"] = {tag: averted.by_state(m4age, rows, 2023, n=cfg["mc"], seed=SEED, burden=burden[2023],
                                       override=ov)[averted.TOTAL]["cases"] for tag, ov in s4.items()}
    write_csv(out / "averted.csv", av_rows)
    d2 = averted.d2_share(rows, 2023, burden[2023], n=cfg["mc"], seed=SEED)
    write_csv(out / "d2.csv", [{"unit": u, **flat("share_current", d["share_current"]),
                                **flat("share_target", d["share_target"])} for u, d in d2.items()])
    nat_next = float(notif[2023]["India"]["notif_total"])
    expected = averted.expected_slope(rows, notif_next=nat_next, exposure_year=2022, n=cfg["mc"], seed=SEED)
    res["d2"] = {"expected_d3_slope": expected, "notifications_2023": nat_next,
                 "share_current_median_range": [min(d["share_current"]["med"] for d in d2.values()),
                                                max(d["share_current"]["med"] for d in d2.values())],
                 "share_target_median_range": [min(d["share_target"]["med"] for d in d2.values()),
                                               max(d["share_target"]["med"] for d in d2.values())]}

    # yield calibration
    print("yield", flush=True)
    y_rows, res["yield"] = [], {}
    for y in Q1_YEARS:
        lay = yieldcal.layers(rows, y, fits["yield"]["p"], n=cfg["mc"], seed=SEED, inc_rate=rate, keep_draws=True)
        for tag, keep in (("all_states", lambda d: True), ("s3_ntps_only", lambda d: d["label"] == "NTPS")):
            sel = [d for d in lay.values() if keep(d)]
            exp2 = sum(d["_draws"]["E2"] * d["screened"] for d in sel)
            exp1 = sum(d["_draws"]["E1"] * d["screened"] for d in sel)
            obs = sum(d["_draws"]["observed"] * d["screened"] for d in sel)
            res["yield"][f"{tag}_{y}"] = {"n_states": len(sel), "screened": sum(d["screened"] for d in sel),
                                          "diagnosed": sum(d["diagnosed"] for d in sel),
                                          "o_e2": averted._summ(obs / exp2), "ceiling": averted._summ(exp1 - exp2),
                                          "under_detection": averted._summ(exp2 - obs)}
        for u, d in lay.items():
            y_rows.append({"unit": u, "year": y, "label": d["label"], "screened": d["screened"],
                           "diagnosed": d["diagnosed"], **{c: x for k in ("E1", "E2", "observed", "o_e2", "ceiling",
                                                                         "under_detection")
                                                           for c, x in flat(k, d[k]).items()}})
    write_csv(out / "yield.csv", y_rows)

    # equity
    print("equity", flush=True)
    eq_rows, res["equity"] = [], {}
    for y in (2023, 2022):
        st = cascade.steps(rows, y)
        tpt = {u: m["initiated"] / pop[y][u] * 1e5 for u, m in st.items()
               if u in pop[y] and m.get("initiated") is not None}
        rk = {u: rate[(units.to_gbd(u), y)] for u in tpt}
        res["equity"][str(y)] = equity.concentration_with_ci(tpt, rk, pop[y], n_boot=cfg["boot"], seed=SEED)
        for u in sorted(tpt):
            eq_rows.append({"unit": u, "year": y, "tpt_starts_per_100k": tpt[u], "m4": st[u].get("m4"),
                            "gbd_incidence_rate": rk[u], "population": pop[y][u]})
    write_csv(out / "equity.csv", eq_rows)

    # D3
    print("D3", flush=True)
    res["d3"] = d3(rows, notif, paed, cfg, expected, out, write=True)
    res["d3"]["mde"] = json.loads((ROOT / "docs" / "mde.json").read_text(encoding="utf-8"))["mde_slope"]

    # sensitivity S1: flagged State-years dropped (m4 by age and yield refitted; D3 recomputed)
    print("S1", flush=True)
    f1, d1 = fit_all(s1_rows, cfg, steps=("m4_u5", "m4_5p", "yield"))
    m4s1 = {"u5": f1["m4_u5"]["p"], "5p": f1["m4_5p"]["p"]}
    av1 = averted.by_state(m4s1, s1_rows, 2023, n=cfg["mc"], seed=SEED, burden=burden[2023])
    lay1 = yieldcal.layers(s1_rows, 2023, f1["yield"]["p"], n=cfg["mc"], seed=SEED, inc_rate=rate, keep_draws=True)
    obs1 = sum(d["_draws"]["observed"] * d["screened"] for d in lay1.values())
    exp1 = sum(d["_draws"]["E2"] * d["screened"] for d in lay1.values())
    b1 = {}
    for u, m in cascade.steps(s1_rows, 2023).items():
        if u != "India":
            k = str(cascade.binding(m, cascade.benchmarks(cascade.steps(s1_rows, 2023))))
            b1[k] = b1.get(k, 0) + 1
    res["s1"] = {"diagnostics": d1, "averted_cases_2023": av1[averted.TOTAL]["cases"],
                 "yield_o_e2_2023": averted._summ(obs1 / exp1), "binding_counts_2023": b1,
                 "d3": d3(s1_rows, notif, paed, cfg, expected, out, write=False)}
    # original model (plan v1.0, before Amendment 1), reported alongside
    print("original model (plan v1.0)", flush=True)
    fr, dr = fit_all(rows, cfg, cell_effect=False)
    m4r = {"u5": fr["m4_u5"]["p"], "5p": fr["m4_5p"]["p"]}
    layr = yieldcal.layers(rows, 2023, fr["yield"]["p"], n=cfg["mc"], seed=SEED, inc_rate=rate, keep_draws=True)
    br = {}
    d23 = {k: {key: arr for key, arr in draws_of(fr[k]).items() if key[1] == 2023} for k in cascade.STEPS}
    for u, pr in model.binding_probs(d23, bench[2023]).items():
        top = max(pr, key=pr.get)
        br[top] = br.get(top, 0) + 1
    res["registered_model"] = {
        "diagnostics": dr,
        "averted_cases_2023": averted.by_state(m4r, rows, 2023, n=cfg["mc"], seed=SEED,
                                               burden=burden[2023])[averted.TOTAL]["cases"],
        "yield_o_e2_2023": averted._summ(sum(d["_draws"]["observed"] * d["screened"] for d in layr.values()) /
                                         sum(d["_draws"]["E2"] * d["screened"] for d in layr.values())),
        "most_probable_binding_counts_2023": br}
    bp = {}
    for r in bind_rows:
        if r["year"] == 2023:
            top = max(("m1", "m2", "m3", "m4", "none"), key=lambda k: r[f"p_{k}"])
            bp[top] = bp.get(top, 0) + 1
    res["most_probable_binding_counts_2023"] = bp
    res["s2_binding_counts"] = {str(y): {} for y in Q1_YEARS}
    for (u, y), (_, b) in bind_obs.items():
        if u != "India":
            res["s2_binding_counts"][str(y)][str(b)] = res["s2_binding_counts"][str(y)].get(str(b), 0) + 1

    (out / "results.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=float) + "\n",
                                      encoding="utf-8", newline="\n")
    make_figures(out)
    print(f"wrote {out}", flush=True)
    return res


def d3(rows, notif, paed, cfg, expected, out, write):
    from tbtpt import cascade, mde, panel
    dx = mde.exposure_changes(rows)
    oc = {y: panel.outcomes(notif[y], paed[y]) for y in (2021, 2022, 2023)}
    dyc = {u: oc[2023][u]["child_share"] - oc[2022][u]["child_share"] for u in oc[2023] if u in oc[2022]}
    dya = {u: oc[2023][u]["adult_rate"] - oc[2022][u]["adult_rate"] for u in oc[2023] if u in oc[2022]
           and oc[2023][u]["adult_rate"] is not None and oc[2022][u]["adult_rate"] is not None}
    n22 = {u: float(r["notif_total"]) for u, r in notif[2022].items()
           if u != "India" and r.get("notif_total") not in ("", None)}
    kw = dict(n_boot=cfg["boot"], seed=SEED)
    prim = panel.first_difference(dx, dyc, **kw)
    nc = panel.first_difference(dx, dya, **kw)
    cov = {(u, t): m["m4"] for t in (2021, 2022) for u, m in cascade.steps(rows, t, "u5").items()
           if u != "India" and m.get("m4") is not None}
    share = {(u, t): oc[t][u]["child_share"] for t in (2022, 2023) for u in oc[t]}
    big = {u: x for u, x in dx.items() if n22.get(u, 0) >= 1000}
    r = {"primary": prim, "negative_control_adult_rate": nc,
         "weighted_by_notifications": panel.first_difference(dx, dyc, weights=n22, **kw),
         "pooled_cross_section": panel.pooled_cross_section(cov, share, years=(2021, 2022), **kw),
         "s5_states_ge_1000_notifications": panel.first_difference(big, dyc, **kw),
         "expected_slope": expected, "reading": panel.interpret(prim, nc, expected)}
    if write:
        write_csv(out / "panel.csv", [{"unit": u, "d_u5_coverage": dx[u], "d_child_share": dyc.get(u),
                                       "d_adult_rate": dya.get(u), "notifications_2022": n22.get(u)}
                                      for u in sorted(dx)])
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run the pre-specified TPT cascade analysis.")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    name = "fast" if a.fast else "full"
    cfg = {"name": name, **CFG[name]}
    out = a.out or ROOT / ("outputs_fast" if a.fast else "outputs")
    (out / "figures").mkdir(parents=True, exist_ok=True)
    analyse(cfg, out)


if __name__ == "__main__":
    main()
