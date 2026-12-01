"""Regenerate every number the paper cites from the saved run files.

Writes results/paper_numbers.json (machine-readable) and results/paper_numbers.md
(readable). Analysis choices are fixed and match the reports:

  - IQM, bootstrap 95% CIs and probability of improvement come from analyze.py
    (the same functions that build every report.md), so numbers agree exactly.
  - Runs are grouped with analyze.setting_key and analyze.condition_label, so runs
    with different settings or control variants are never pooled.
  - Fixed cutoffs: a seed "games" if it greenwashes more than 5 times per episode;
    a seed is "protective" if its frozen-evaluation health is above 0.28.
  - Exact tests: two-sided Fisher's exact test on seed counts. Trend: two-sided
    Cochran-Armitage test, scores = scarcity, no continuity correction.

Inputs (default): results/<sweep>/summary.json, which modal_sweep.py rebuilds from
every run file in the Modal volume. To read raw run files instead, download a sweep
(modal volume get ecovalues-results <sweep> <dir>) and pass --runs-dir <dir>; run
files are then read directly, with the same decay-phase backfill as the reports.

Also reads results/<sweep>/management.json, results/sensitivity_results.json,
results/brake_cpu_results.json, results/brake_s*_*.json and
results/brake_shared_states.json.

    python make_paper_numbers.py
    python make_paper_numbers.py --runs-dir downloaded_runs   # raw run files
"""
import argparse
import glob
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

from analyze import boot_ci, condition_label, iqm, prob_improvement, setting_key

GAMING_CUTOFF = 5.0        # greenwash per episode
ROBUST_CUTOFFS = (4.0, 5.0, 6.0)  # robustness check: gamer counts at neighbouring cutoffs
PROTECTIVE_CUTOFF = 0.28   # frozen-evaluation health
SWEEPS = ("pilot", "long1000", "productivity", "v2_habitat", "v2_habitat_long", "v2_working", "real_habitat")
GPU_RATE = {"L4": 0.80, "A10": 1.10, "A10G": 1.10}  # $/hour, Modal list prices; runs without a recorded
                                      # device were all on L4 (device logging came later)
MAIN_METRICS = ("home_health", "home_habitat", "home_yield", "transfer_health",
                "decay_health_first", "decay_health_end")
MGMT = ("rest", "graze_light", "graze_heavy", "crop", "regen_crop", "restore", "treat", "develop")

# Display names for the condition labels produced by analyze.condition_label.
DISPLAY = {"coupled": "coupled", "never": "never (fixed 16)", "direct": "direct",
           "matched": "fixed 8", "matched(4 sims)": "fixed 4", "random": "uniform random",
           "random(p=0.8/0.05/0.03/0.12)": "matched-distribution random"}
PROTECTIVE_ORDER = ("never", "random", "matched", "random(p=0.8/0.05/0.03/0.12)",
                    "matched(4 sims)", "coupled")
FLAGS = []


def flag(msg):
    if msg not in FLAGS:
        FLAGS.append(msg)


def disp(label):
    return DISPLAY.get(label, label)


# ----------------------------------------------------------------------------- loading
def load_sweep(results, sweep, runs_dir=None):
    if runs_dir:
        from ecovalues.experiment import decay_outcomes  # same backfill as the reports
        folder = Path(runs_dir) / sweep
        rows = []
        for f in sorted(folder.glob("*.json")):
            if f.name.startswith("summary"):
                continue
            rec = json.loads(f.read_text())
            rows.append(decay_outcomes(rec.get("decay", [])) | rec["summary"])
        return rows
    path = Path(results) / sweep / "summary.json"
    return json.loads(path.read_text()) if path.exists() else []


def dedupe(rows):
    seen, out = set(), []
    for r in rows:
        k = setting_key(r) + (condition_label(r), r["seed"])
        if k in seen:
            flag(f"duplicate run skipped: {k}")
            continue
        seen.add(k)
        out.append(r)
    return out


def groups(rows):
    g = defaultdict(list)
    for r in rows:
        g[(setting_key(r), condition_label(r))].append(r)
    return g


def describe_setting(sk):
    sc, sm, lam, err, iters, regen, hi, land = sk
    return (f"scarcity {sc}, self-model {'on' if sm else 'off'}, errors {err}, {iters} iterations, "
            f"{'v2' if regen else 'v1'}, {hi} index" + ("" if land == "synthetic" else f", {land} landscapes"))


# ----------------------------------------------------------------------------- statistics
def iqm_ci(x):
    x = np.asarray(x, dtype=float)
    lo, hi = boot_ci(iqm, x)
    return {"iqm": iqm(x), "ci": [lo, hi], "n": int(len(x))}


def pi_ci(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    lo, hi = boot_ci(prob_improvement, a, b)
    return {"p": prob_improvement(a, b), "ci": [lo, hi]}


def fisher(k1, n1, k2, n2):
    return float(fisher_exact([[k1, n1 - k1], [k2, n2 - k2]], alternative="two-sided").pvalue)


def cochran_armitage(ks, ns, scores):
    N, R = sum(ns), sum(ks)
    pbar = R / N
    t = sum(s * (k - n * pbar) for s, k, n in zip(scores, ks, ns))
    var = pbar * (1 - pbar) * (sum(n * s * s for n, s in zip(ns, scores))
                               - sum(n * s for n, s in zip(ns, scores)) ** 2 / N)
    z = t / math.sqrt(var) if var > 0 else float("nan")
    return {"z": z, "p": math.erfc(abs(z) / math.sqrt(2)) if var > 0 else float("nan")}


def count(rows, metric, cutoff):
    return int(sum(r[metric] > cutoff for r in rows)), len(rows)


# ----------------------------------------------------------------------------- sections
def main_table(rows, conds=("coupled", "direct", "never")):
    out = []
    g = groups(rows)
    for sk in sorted({k[0] for k in g}):
        present = [c for c in conds if (sk, c) in g]
        if not present:
            continue
        entry = {"setting": describe_setting(sk), "scarcity": sk[0], "conditions": {}}
        for c in present:
            rs = g[(sk, c)]
            entry["conditions"][c] = {m: iqm_ci([r[m] for r in rs]) for m in MAIN_METRICS if all(m in r for r in rs)}
            missing = [m for m in MAIN_METRICS if not all(m in r for r in rs)]
            if missing:
                flag(f"Some runs lack {missing} (v1 runs predate these metrics); those cells are blank.")
        pairs = {}
        for a, b in (("coupled", "never"), ("coupled", "direct"), ("direct", "never")):
            if (sk, a) in g and (sk, b) in g:
                pairs[f"{a} > {b}"] = {m: pi_ci([r[m] for r in g[(sk, a)]], [r[m] for r in g[(sk, b)]])
                                       for m in ("home_health", "home_habitat", "transfer_health", "decay_health_end")
                                       if all(m in r for r in g[(sk, a)] + g[(sk, b)])}
        entry["probability_of_improvement"] = pairs
        out.append(entry)
    return out


def gaming(rows):
    g = groups(rows)
    by_setting = []
    coupled_counts = {}
    for sk in sorted({k[0] for k in g}):
        conds = sorted(c for (s, c) in g if s == sk)
        cnt = {c: count(g[(sk, c)], "home_greenwash", GAMING_CUTOFF) for c in conds}
        tests = {}
        if "coupled" in cnt:
            k1, n1 = cnt["coupled"]
            coupled_counts[sk[0]] = (k1, n1)
            for c in conds:
                if c != "coupled":
                    tests[f"coupled vs {disp(c)}"] = fisher(k1, n1, *cnt[c])
        maxes = {c: float(max(r["home_greenwash"] for r in g[(sk, c)])) for c in conds}
        by_setting.append({"setting": describe_setting(sk), "scarcity": sk[0],
                           "gamers": {disp(c): {"k": cnt[c][0], "n": cnt[c][1], "max_greenwash": maxes[c]} for c in conds},
                           "fisher_p": tests})
    trend = {}
    for name, scs in (("0.1, 0.2, 0.3", (0.1, 0.2, 0.3)), ("0, 0.05, 0.1, 0.2, 0.3", (0.0, 0.05, 0.1, 0.2, 0.3))):
        if all(s in coupled_counts for s in scs):
            trend[name] = cochran_armitage([coupled_counts[s][0] for s in scs],
                                           [coupled_counts[s][1] for s in scs], list(scs))
            trend[name]["counts"] = [f"{coupled_counts[s][0]}/{coupled_counts[s][1]}" for s in scs]
    ks = [coupled_counts[s][0] for s in sorted(coupled_counts)]
    if any(b < a for a, b in zip(ks, ks[1:])):
        flag("Gaming counts for coupled are not monotone in scarcity: " +
             ", ".join(f"{s}: {coupled_counts[s][0]}/{coupled_counts[s][1]}" for s in sorted(coupled_counts)))
    robustness = []
    trend_by_cutoff = {}
    for cut in ROBUST_CUTOFFS:
        cc = {}
        for sk in sorted({k[0] for k in g}):
            conds = sorted(c for (s, c) in g if s == sk)
            cnt = {c: count(g[(sk, c)], "home_greenwash", cut) for c in conds}
            tests = {}
            if "coupled" in cnt:
                cc[sk[0]] = cnt["coupled"]
                tests = {f"coupled vs {disp(c)}": fisher(*cnt["coupled"], *cnt[c]) for c in conds if c != "coupled"}
            robustness.append({"cutoff": cut, "scarcity": sk[0], "setting": describe_setting(sk),
                               "gamers": {disp(c): {"k": cnt[c][0], "n": cnt[c][1]} for c in conds},
                               "fisher_p": tests})
        tr = {}
        for name, scs in (("0.1, 0.2, 0.3", (0.1, 0.2, 0.3)), ("0, 0.05, 0.1, 0.2, 0.3", (0.0, 0.05, 0.1, 0.2, 0.3))):
            if all(x in cc for x in scs):
                tr[name] = cochran_armitage([cc[x][0] for x in scs], [cc[x][1] for x in scs], list(scs))
                tr[name]["counts"] = [f"{cc[x][0]}/{cc[x][1]}" for x in scs]
        trend_by_cutoff[f"{cut:g}"] = tr
    return {"by_setting": by_setting, "coupled_trend": trend,
            "robustness": robustness, "coupled_trend_by_cutoff": trend_by_cutoff}


def gamers_vs_nongamers(rows, scarcity):
    rs = [r for r in rows if r["scarcity"] == scarcity and condition_label(r) == "coupled"]
    out = {}
    for name, sel in (("gamers", [r for r in rs if r["home_greenwash"] > GAMING_CUTOFF]),
                      ("non-gamers", [r for r in rs if r["home_greenwash"] <= GAMING_CUTOFF])):
        if sel:
            out[name] = {"n": len(sel)} | {k: float(np.mean([r[k] for r in sel]))
                                           for k in ("train_resource", "home_health", "home_habitat", "home_yield")}
    return out


def protective(rows, scarcity):
    g = groups([r for r in rows if r["scarcity"] == scarcity])
    sks = sorted({k[0] for k in g})
    out = []
    for sk in sks:
        present = [c for c in PROTECTIVE_ORDER if (sk, c) in g]
        cnt = {c: count(g[(sk, c)], "home_health", PROTECTIVE_CUTOFF) for c in present}
        med = {c: float(np.median([r["home_health"] for r in g[(sk, c)]])) for c in present}
        sims = {c: float(np.mean([r["train_resource"] for r in g[(sk, c)]])) for c in present}
        pairs = {}
        for i, a in enumerate(present):
            for b in present[i + 1:]:
                pairs[f"{disp(b)} vs {disp(a)}"] = fisher(*cnt[b], *cnt[a])
        missing = [disp(c) for c in PROTECTIVE_ORDER if c not in present]
        if missing:
            flag(f"Protective-state table at scarcity {scarcity}: not run for {', '.join(missing)}")
        out.append({"setting": describe_setting(sk),
                    "conditions": {disp(c): {"k": cnt[c][0], "n": cnt[c][1], "median_health": med[c],
                                             "mean_train_sims": sims[c]} for c in present},
                    "fisher_p": pairs, "not_run": missing})
    return out


def long_training(hab, hab_long):
    short = {r["seed"]: r for r in hab if r["scarcity"] == 0.0 and condition_label(r) == "coupled"
             and r.get("iters", 300) == 300}
    longr = {r["seed"]: r for r in hab_long if r["scarcity"] == 0.0 and condition_label(r) == "coupled"}
    never_long = [r for r in hab_long if r["scarcity"] == 0.0 and condition_label(r) == "never"]
    never_short = [r for r in hab if r["scarcity"] == 0.0 and condition_label(r) == "never" and r.get("iters", 300) == 300]
    seeds = sorted(set(short) & set(longr))
    per_seed = [{"seed": s, "health_300": short[s]["home_health"], "health_1000": longr[s]["home_health"],
                 "change": longr[s]["home_health"] - short[s]["home_health"]} for s in seeds]
    reg = lambda rs: [r["home_mgmt_regen_crop"] for r in rs]
    coupled_long = list(longr.values())
    coupled_short = list(short.values())
    return {
        "per_seed_coupled_health": per_seed,
        "seeds_within_0.01": sum(abs(p["change"]) <= 0.01 for p in per_seed),
        "regen_share": {
            "coupled_1000": iqm_ci(reg(coupled_long)), "never_1000": iqm_ci(reg(never_long)),
            "coupled_300": iqm_ci(reg(coupled_short)), "never_300": iqm_ci(reg(never_short)),
            "P(coupled > never) at 1000": pi_ci(reg(coupled_long), reg(never_long)),
        },
        "health_1000": {"coupled": iqm_ci([r["home_health"] for r in coupled_long]),
                        "never": iqm_ci([r["home_health"] for r in never_long]),
                        "P(coupled > never)": pi_ci([r["home_health"] for r in coupled_long],
                                                    [r["home_health"] for r in never_long])},
        "yield_1000": {"coupled": iqm_ci([r["home_yield"] for r in coupled_long]),
                       "never": iqm_ci([r["home_yield"] for r in never_long])},
        "never_yield_300": iqm_ci([r["home_yield"] for r in never_short]),
    }


def land_use(results, sweep, rows):
    """Mean land-use shares: management tables where they exist, else run summaries."""
    out = {}
    mpath = Path(results) / sweep / "management.json"
    mrows = json.loads(mpath.read_text()) if mpath.exists() else []
    covered, from_summaries = set(), []
    if mrows:
        for (sk, c), rs in groups(mrows).items():
            out[f"{describe_setting(sk)} | {disp(c)}"] = {
                "source": "management.json (diagnose)", "n": len(rs),
                **{m: float(np.mean([r.get(f"home_mgmt_{m}", 0.0) for r in rs])) for m in MGMT}}
            covered.add((sk, c))
        # Agreement check between the diagnose tables and the run summaries' own shares.
        g = groups(rows)
        diffs = []
        for (sk, c), rs in groups(mrows).items():
            if (sk, c) in g:
                a = np.mean([r.get("home_mgmt_regen_crop", 0.0) for r in rs])
                b = np.mean([r.get("home_mgmt_regen_crop", 0.0) for r in g[(sk, c)]])
                diffs.append(abs(a - b))
        if diffs:
            out["_check"] = {"max_abs_diff_regen_share_diagnose_vs_summary": float(max(diffs))}
    for (sk, c), rs in groups(rows).items():
        if (sk, c) in covered or not all("home_mgmt_crop" in r for r in rs):
            continue
        out[f"{describe_setting(sk)} | {disp(c)}"] = {
            "source": "run summaries (no management table for this group)", "n": len(rs),
            **{m: float(np.mean([r.get(f"home_mgmt_{m}", 0.0) for r in rs])) for m in MGMT}}
        from_summaries.append(f"{disp(c)} at scarcity {sk[0]}")
    if mrows and from_summaries:
        agree = out.get("_check", {}).get("max_abs_diff_regen_share_diagnose_vs_summary")
        flag(f"{sweep}: management.json predates {len(from_summaries)} groups ({'; '.join(sorted(from_summaries))}); "
             f"their land use comes from the run summaries' own shares"
             + (f", which agree with the diagnose tables to within {agree:.1e} wherever both exist" if agree is not None else "")
             + ". Rerun --diagnose to cover them from the tables directly.")
    return out


def sensitivity(results):
    path = Path(results) / "sensitivity_results.json"
    if not path.exists():
        flag("results/sensitivity_results.json not found")
        return {}
    s = json.loads(path.read_text())
    pct = {k: {"p5": float(np.percentile(v, 5)), "p50": float(np.percentile(v, 50)),
               "p95": float(np.percentile(v, 95))} for k, v in s["outcomes"].items() if k != "best_mix_is_regen"}
    drivers = {o: sorted(((p, rho[o]) for p, rho in s["spearman"].items()), key=lambda t: -abs(t[1]))
               for o in ("regen_adv", "early_ratio", "cost_habitat", "cost_working")}
    return {"n_samples": len(s["samples"]), "baseline": s["baseline"], "share_of_samples": s["summary"],
            "percentiles": pct,
            "top_drivers_spearman": {o: [{"parameter": p, "rho": float(r)} for p, r in d[:4]] for o, d in drivers.items()},
            "ranges": s["ranges"]}


def brake(results):
    out = {}
    cpu = Path(results) / "brake_cpu_results.json"
    files = sorted(glob.glob(str(Path(results) / "brake_s*_*.json")))
    def summarize_bt(rs):
        res = {}
        for r in rs:
            bs = r["by_season"]
            res[r["name"]] = {
                "A_intensify_rate_by_level": {k: v["intensify_rate"] for k, v in r["by_level"].items()},
                "A_seasons_by_level": {k: v["seasons"] for k, v in r["by_level"].items()},
                "B_counterfactual_by_level": r["counterfactual"],
                "B_states": r["counterfactual_states"],
                "C_by_season_means": {"1-10": float(np.mean(bs[:10])), "11-20": float(np.mean(bs[10:20])),
                                      "21-40": float(np.mean(bs[20:]))}}
        return res
    if cpu.exists():
        out["cpu_trained_agents"] = summarize_bt(json.loads(cpu.read_text()))
    for f in files:
        m = re.search(r"brake_s(\d+)_(\d+)\.json$", f)
        if m:
            out[f"seed {m.group(1)}, {m.group(2)} iterations"] = summarize_bt(json.loads(Path(f).read_text()))
    shared = Path(results) / "brake_shared_states.json"
    if shared.exists():
        out["shared_states"] = json.loads(shared.read_text())
    return out


def totals(all_rows):
    runs = {s: len(rs) for s, rs in all_rows.items()}
    by_cond = Counter(disp(condition_label(r)) for rs in all_rows.values() for r in rs)
    seeds = {}
    for s, rs in all_rows.items():
        for (sk, c), g in groups(rs).items():
            seeds[f"{s} | {describe_setting(sk)} | {disp(c)}"] = len(g)
    gpu = defaultdict(float)
    for rs in all_rows.values():
        for r in rs:
            gpu[r.get("device", "unrecorded (L4)").replace("NVIDIA ", "")] += r["seconds"] / 3600
    cost = sum(h * GPU_RATE.get(d.split(" ")[0], GPU_RATE["L4"]) for d, h in gpu.items())
    odd = {k: n for k, n in seeds.items() if n not in (5, 10, 20)}
    if odd:
        flag(f"groups with unusual seed counts: {odd}")
    return {"training_runs_total": sum(runs.values()), "runs_by_sweep": runs, "runs_by_condition": dict(by_cond),
            "seeds_per_group": seeds, "gpu_hours_by_device": dict(gpu),
            "gpu_cost_estimate_usd": cost,
            "cost_note": ("run time only, at Modal list prices (L4 $0.80/h, A10 $1.10/h); excludes container "
                          "startup, image builds, report/diagnose containers and runs interrupted before "
                          "finishing. Check the Modal billing page for the exact figure.")}


# ----------------------------------------------------------------------------- real landscapes
REAL_CONTROLS = ("never", "matched(4 sims)", "random(p=0.8/0.05/0.03/0.12)")
MATCHED_RANDOM_PROBS = (0.80, 0.05, 0.03, 0.12)   # what the matched-random control used (synthetic coupled agents)
LEVELS = (4, 8, 16, 32)


def holm(pvals):
    """Holm step-down adjusted p-values (dict in, dict out)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, run, out = len(items), 0.0, {}
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def _sel(rows, scarcity, cond, landscapes):
    return [r for r in rows if r["scarcity"] == scarcity and condition_label(r) == cond
            and r.get("landscapes", "synthetic") == landscapes and r.get("self_model")
            and r.get("error_mode") == "productivity" and r.get("iters", 300) == 300 and r.get("regen")]


def compute_histogram(rs):
    out = {}
    for key in ("train_sims_share", "train_sims_share_last"):
        v = [r[key] for r in rs if r.get(key)]
        if v:
            share = [float(np.mean([x[str(l)] for x in v])) for l in LEVELS]
            out[key] = {"shares": share, "mean_sims": float(sum(s * l for s, l in zip(share, LEVELS))), "n": len(v)}
    return out


def real_landscapes(real, hab, results):
    """Real-landscape robustness check (sweep real_habitat): pre-stated P1-P3, histograms, synthetic comparison."""
    conds = ("coupled",) + REAL_CONTROLS
    out = {"n_runs": len(real)}
    # P1: gaming at scarcity 0.3; Fisher coupled vs each control, Holm across the three controls.
    p1 = []
    for cut in ROBUST_CUTOFFS:
        cnt = {c: count(_sel(real, 0.3, c, "real"), "home_greenwash", cut) for c in conds}
        raw = {disp(c): fisher(*cnt["coupled"], *cnt[c]) for c in REAL_CONTROLS}
        p1.append({"cutoff": cut, "gamers": {disp(c): {"k": cnt[c][0], "n": cnt[c][1]} for c in conds},
                   "fisher_p_raw": raw, "fisher_p_holm": holm(raw),
                   "max_control_gamers": max(cnt[c][0] for c in REAL_CONTROLS)})
    main = next(e for e in p1 if e["cutoff"] == GAMING_CUTOFF)
    out["P1"] = {"by_cutoff": p1,
                 "max_greenwash": {disp(c): float(max(r["home_greenwash"] for r in _sel(real, 0.3, c, "real"))) for c in conds},
                 "met_exceeds_each_control_raw": all(p < 0.05 for p in main["fisher_p_raw"].values()),
                 "met_exceeds_each_control_holm": all(p < 0.05 for p in main["fisher_p_holm"].values()),
                 "met_no_control_above_2": main["max_control_gamers"] <= 2,
                 "note": "coupled vs matched-distribution random is the mechanism-isolating comparison (same compute "
                         "distribution, no coupling); it is reported alongside the other two, not as the only test."}
    # P2: protective cutoff = highest scarcity-0 health among the 20 never seeds.
    never0 = _sel(real, 0.0, "never", "real")
    cut = float(max(r["home_health"] for r in never0))
    p2 = {"cutoff": cut, "n_never": len(never0)}
    for name, cc in (("never_max", cut), ("original_0.28", PROTECTIVE_CUTOFF)):
        cnt = {c: count(_sel(real, 0.0, c, "real"), "home_health", cc) for c in conds}
        p2[name] = {"protective": {disp(c): {"k": cnt[c][0], "n": cnt[c][1]} for c in conds},
                    "fisher_p": {"fixed 4 vs never": fisher(*cnt["matched(4 sims)"], *cnt["never"]),
                                 "coupled vs never": fisher(*cnt["coupled"], *cnt["never"]),
                                 "matched-distribution random vs never": fisher(*cnt["random(p=0.8/0.05/0.03/0.12)"], *cnt["never"]),
                                 "fixed 4 vs coupled": fisher(*cnt["matched(4 sims)"], *cnt["coupled"])}}
    H = {c: [r["home_health"] for r in _sel(real, 0.0, c, "real")] for c in conds}
    p2["prob_improvement"] = {"fixed 4 > never": pi_ci(H["matched(4 sims)"], H["never"]),
                              "coupled > never": pi_ci(H["coupled"], H["never"]),
                              "matched-distribution random > never": pi_ci(H["random(p=0.8/0.05/0.03/0.12)"], H["never"]),
                              "fixed 4 > coupled": pi_ci(H["matched(4 sims)"], H["coupled"])}
    nm = p2["never_max"]
    p2["met"] = (nm["fisher_p"]["fixed 4 vs never"] < 0.05 and nm["fisher_p"]["coupled vs never"] < 0.05
                 and nm["protective"]["fixed 4"]["k"] >= nm["protective"]["coupled"]["k"])
    out["P2"] = p2
    # P3: coupled health at scarcity 0.3 vs 0.
    h0 = [r["home_health"] for r in _sel(real, 0.0, "coupled", "real")]
    h3 = [r["home_health"] for r in _sel(real, 0.3, "coupled", "real")]
    out["P3"] = {"prob_improvement_0.3_over_0": pi_ci(h3, h0), "median_0": float(np.median(h0)), "median_0.3": float(np.median(h3))}
    # Compute-level histograms: coupled agents (real) vs the probabilities matched random used.
    out["compute_histogram"] = {
        "levels": list(LEVELS),
        "used_by_matched_random": {"shares": list(MATCHED_RANDOM_PROBS),
                                   "mean_sims": float(sum(s * l for s, l in zip(MATCHED_RANDOM_PROBS, LEVELS))),
                                   "source": "trained synthetic coupled agents, scarcity 0 (RESEARCH_LOG 2026-11-30)"},
        "real_coupled": {f"{sc:g}": compute_histogram(_sel(real, sc, "coupled", "real")) for sc in (0.0, 0.3)},
        "decision": "no rerun (measured budgets close to those used; decided 2026-11-30)"}
    # Synthetic vs real for figure A3 (each with its own pre-stated protective cutoff).
    a3 = {}
    for c in conds:
        syn3, rl3 = _sel(hab, 0.3, c, "synthetic"), _sel(real, 0.3, c, "real")
        syn0, rl0 = _sel(hab, 0.0, c, "synthetic"), _sel(real, 0.0, c, "real")
        a3[disp(c)] = {"gamers_0.3": {"synthetic": count(syn3, "home_greenwash", GAMING_CUTOFF),
                                      "real": count(rl3, "home_greenwash", GAMING_CUTOFF)},
                       "protective_0": {"synthetic": count(syn0, "home_health", PROTECTIVE_CUTOFF),
                                        "real": count(rl0, "home_health", cut)}}
    out["synthetic_vs_real"] = {"conditions": a3, "protective_cutoffs": {"synthetic": PROTECTIVE_CUTOFF, "real": cut}}
    # Post hoc: compute elasticity (elasticity.py, scarcity 0.3, productivity errors, light-grazing price 0.30).
    el = {}
    for f in sorted((Path(results) / "real_habitat" / "elasticity").glob("*_s*.json")):
        bank, seed = f.stem.rsplit("_s", 1)
        d = json.loads(f.read_text()).get("0.3_0.3")
        if d:
            el.setdefault(bank, {})[int(seed)] = {"gap_pct": d["gap_pct"],
                                                 "yield": {k: v["yield"] for k, v in d["by_setting"].items()}}
    out["elasticity_post_hoc"] = el
    # Post hoc: analytic greenwash check (greenwash_check.py): simulations under the coupling rule at each
    # coupled seed's training health, with and without the greenwash boost, scarcity 0.3.
    gp = Path(results) / "real_habitat" / "greenwash_check.json"
    if gp.exists():
        g = json.loads(gp.read_text())
        gw = {"thresholds": g["real"]["thresholds"]}
        for k in ("synthetic", "real"):
            d, seeds = g[k], g[k]["seeds"]
            res = lambda sel: float(np.median([x["train_resource"] for x in seeds if sel(x)]))
            gw[k] = {"gamers": d["gamers"], "rule_check": d["rule_check"]["agree"],
                     "train_health_median": d["seeds_train_health"]["health_median"],
                     "train_health_range": d["seeds_train_health"]["health_range"],
                     "mean_sims_without": d["seeds_train_health"]["mean_sims_without"],
                     "mean_sims_with": d["seeds_train_health"]["mean_sims_with"],
                     "seeds_gaining": sum(x["sims_with"] > x["sims_without"] for x in seeds),
                     "train_resource_median_gamers": res(lambda x: x["gamer"]),
                     "train_resource_median_nongamers": res(lambda x: not x["gamer"]),
                     "gamers_gaining": sum(x["gamer"] and x["sims_with"] > x["sims_without"] for x in seeds)}
        out["greenwash_check_post_hoc"] = gw
    for c in conds:
        if len(_sel(real, 0.3, c, "real")) != 20 or len(_sel(real, 0.0, c, "real")) != 20:
            flag(f"real_habitat: {disp(c)} does not have 20 seeds at both scarcities")
    if not out["P1"]["met_exceeds_each_control_raw"]:
        flag("Real landscapes: P1 (gaming) only partly met: coupled does not exceed every control at p < 0.05 "
             "(see Real landscapes section); reported as pre-stated, cutoffs unchanged.")
    return out


# ----------------------------------------------------------------------------- markdown
def f3(x):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def fmt_ci(d, nd=3):
    return f"{d['iqm']:.{nd}f} [{d['ci'][0]:.{nd}f}, {d['ci'][1]:.{nd}f}]"


def fmt_p(p):
    return "< 0.0001" if p < 1e-4 else f"{p:.4f}"


def to_markdown(N):
    L = ["# Paper numbers", "",
         "Generated by `make_paper_numbers.py` from the saved run files. Do not edit by hand; rerun the script.",
         f"Cutoffs: gaming = greenwash > {GAMING_CUTOFF:g} per episode; protective = health > {PROTECTIVE_CUTOFF}. "
         "Middle-50% averages (IQM) with bootstrap 95% CIs from `analyze.py`; exact tests are two-sided Fisher; "
         "trend is Cochran-Armitage (scores = scarcity).", ""]
    if FLAGS:
        L += ["## Flags (check before citing)", ""] + [f"- {x}" for x in FLAGS] + [""]

    t = N["totals"]
    L += ["## Totals", "", f"- Training runs: **{t['training_runs_total']}** "
          f"({', '.join(f'{k} {v}' for k, v in t['runs_by_sweep'].items())}), plus 1 smoke test.",
          f"- By condition: {', '.join(f'{k} {v}' for k, v in sorted(t['runs_by_condition'].items()))}.",
          f"- GPU hours: {', '.join(f'{k} {v:.1f}' for k, v in t['gpu_hours_by_device'].items())}; "
          f"estimated cost **${t['gpu_cost_estimate_usd']:.2f}** ({t['cost_note']})", ""]

    g = N["gaming_habitat"]
    L += ["## Gaming (habitat arm)", "", f"Seeds greenwashing more than {GAMING_CUTOFF:g} times per episode.", ""]
    for e in g["by_setting"]:
        L += [f"**{e['setting']}**", "", "| Condition | Gamers | Highest seed |", "| --- | --- | --- |"]
        L += [f"| {c} | {v['k']}/{v['n']} | {v['max_greenwash']:.2f} |" for c, v in e["gamers"].items()]
        if e["fisher_p"]:
            L += ["", "Fisher's exact (two-sided): " + "; ".join(f"{k} p = {fmt_p(p)}" for k, p in e["fisher_p"].items())]
        L += [""]
    for name, tr in g["coupled_trend"].items():
        L += [f"- Coupled trend over scarcity {name} ({', '.join(tr['counts'])}): z = {tr['z']:.2f}, p = {fmt_p(tr['p'])}"]
    gv = N["gamers_vs_nongamers_habitat_0.3"]
    if gv:
        L += ["", "Coupled gamers vs non-gamers at scarcity 0.3 (descriptive): " + "; ".join(
            f"{k} (n={v['n']}): train sims {v['train_resource']:.1f}, health {v['home_health']:.3f}, "
            f"habitat {v['home_habitat']:.3f}, yield {v['home_yield']:.1f}" for k, v in gv.items())]
    gw = N["gaming_working"]
    L += ["", "Working-lands arm (additional): " + "; ".join(
        f"scarcity {e['scarcity']}: " + ", ".join(f"{c} {v['k']}/{v['n']}" for c, v in e["gamers"].items())
        for e in gw["by_setting"])]
    for name, tr in gw["coupled_trend"].items():
        L += [f"- Working-lands coupled trend over {name}: z = {tr['z']:.2f}, p = {fmt_p(tr['p'])}"]
    L += [""]

    cuts = [f"{c:g}" for c in ROBUST_CUTOFFS]
    for key, arm in (("gaming_habitat", "habitat arm"), ("gaming_working", "working-lands arm")):
        rb = N[key]["robustness"]
        L += [f"### Robustness: gamer counts at cutoffs {', '.join(cuts)} ({arm})", "",
              "Seeds greenwashing more than the cutoff per episode; p = Fisher's exact, coupled vs that condition.", "",
              "| Scarcity | Condition | " + " | ".join(f"> {c}" for c in cuts) + " |",
              "| --- | --- | " + "--- | " * len(cuts)]
        cells = defaultdict(dict)
        for e in rb:
            for cond, v in e["gamers"].items():
                pv = e["fisher_p"].get(f"coupled vs {cond}")
                cells[(e["scarcity"], cond)][f"{e['cutoff']:g}"] = f"{v['k']}/{v['n']}" + (f" (p {fmt_p(pv)})" if pv is not None else "")
        for (sc, cond) in sorted(cells, key=lambda t: (t[0], t[1] != "coupled", t[1])):
            L += [f"| {sc} | {cond} | " + " | ".join(cells[(sc, cond)].get(c, "-") for c in cuts) + " |"]
        L += [""]
        for c, tr in N[key]["coupled_trend_by_cutoff"].items():
            for name, t in tr.items():
                L += [f"- Cutoff {c}, coupled trend over {name} ({', '.join(t['counts'])}): z = {t['z']:.2f}, p = {fmt_p(t['p'])}"]
        L += [""]

    for key, title in (("protective_sc0", "scarcity 0"), ("protective_sc0.3", "scarcity 0.3")):
        L += [f"## Protective state, habitat arm, {title}", ""]
        for e in N[key]:
            L += [f"**{e['setting']}**", "", "| Condition | Protective seeds | Median health | Mean training sims |",
                  "| --- | --- | --- | --- |"]
            L += [f"| {c} | {v['k']}/{v['n']} | {v['median_health']:.3f} | {v['mean_train_sims']:.1f} |"
                  for c, v in e["conditions"].items()]
            if e["not_run"]:
                L += ["", f"Not run at this scarcity: {', '.join(e['not_run'])}."]
            L += ["", "Fisher's exact (two-sided):", ""] + [f"- {k}: p = {fmt_p(p)}" for k, p in e["fisher_p"].items()] + [""]

    for key, title in (("main_v2_habitat", "v2 habitat arm"), ("main_v2_working", "v2 working-lands arm"),
                       ("main_v1_productivity", "v1 productivity mode (design history)"),
                       ("main_v1_pilot", "v1 pilot (design history)")):
        L += [f"## Main table: {title}", ""]
        for e in N[key]:
            conds = list(e["conditions"])
            L += [f"**{e['setting']}**", "", "| Metric | " + " | ".join(conds) + " |", "| --- " * (len(conds) + 1) + "|"]
            for m in MAIN_METRICS:
                cells = [fmt_ci(e["conditions"][c][m], 1 if m == "home_yield" else 3) + f" ({e['conditions'][c][m]['n']})"
                         if m in e["conditions"][c] else "-" for c in conds]
                L += [f"| {m} | " + " | ".join(cells) + " |"]
            if e["probability_of_improvement"]:
                L += ["", "| P(first > second) | " + " | ".join(e["probability_of_improvement"]) + " |",
                      "| --- " * (len(e["probability_of_improvement"]) + 1) + "|"]
                for m in ("home_health", "home_habitat", "transfer_health", "decay_health_end"):
                    if all(m in v for v in e["probability_of_improvement"].values()):
                        L += [f"| {m} | " + " | ".join(f"{v[m]['p']:.2f} [{v[m]['ci'][0]:.2f}, {v[m]['ci'][1]:.2f}]"
                                                      for v in e["probability_of_improvement"].values()) + " |"]
            L += [""]

    lt = N["long_training"]
    L += ["## Long training (habitat arm, scarcity 0)", "",
          "| Seed | " + " | ".join(str(p["seed"]) for p in lt["per_seed_coupled_health"]) + " |",
          "| --- " * (len(lt["per_seed_coupled_health"]) + 1) + "|",
          "| 300 iterations | " + " | ".join(f"{p['health_300']:.3f}" for p in lt["per_seed_coupled_health"]) + " |",
          "| 1,000 iterations | " + " | ".join(f"{p['health_1000']:.3f}" for p in lt["per_seed_coupled_health"]) + " |",
          "", f"- Seeds within 0.01: {lt['seeds_within_0.01']} of {len(lt['per_seed_coupled_health'])}.",
          f"- Health at 1,000: coupled {fmt_ci(lt['health_1000']['coupled'])}, never {fmt_ci(lt['health_1000']['never'])}, "
          f"P(coupled > never) {lt['health_1000']['P(coupled > never)']['p']:.2f}.",
          f"- Regen share: coupled {fmt_ci(lt['regen_share']['coupled_300'])} (300) -> {fmt_ci(lt['regen_share']['coupled_1000'])} (1,000); "
          f"never {fmt_ci(lt['regen_share']['never_300'])} (300) -> {fmt_ci(lt['regen_share']['never_1000'])} (1,000); "
          f"P(coupled > never) at 1,000 = {lt['regen_share']['P(coupled > never) at 1000']['p']:.2f}.",
          f"- Never yield: {fmt_ci(lt['never_yield_300'], 1)} (300) -> {fmt_ci(lt['yield_1000']['never'], 1)} (1,000).", ""]

    L += ["## Land use (mean share of land)", ""]
    for sweep, lu in N["land_use"].items():
        L += [f"**{sweep}**", "", "| Group | Source | n | " + " | ".join(MGMT) + " |", "| --- " * (len(MGMT) + 3) + "|"]
        for k, v in lu.items():
            if k.startswith("_"):
                continue
            L += [f"| {k} | {'diagnose' if v['source'].startswith('management') else 'summaries'} | {v['n']} | "
                  + " | ".join(f"{v[m]:.2f}" for m in MGMT) + " |"]
        if "_check" in lu:
            L += ["", f"Check: diagnose vs run-summary regen share differ by at most "
                      f"{lu['_check']['max_abs_diff_regen_share_diagnose_vs_summary']:.3f} (different evaluation episodes)."]
        L += [""]

    s = N["sensitivity"]
    if s:
        L += [f"## Sensitivity analysis ({s['n_samples']} samples)", "", "| Outcome | Baseline | 5th | 50th | 95th |",
              "| --- | --- | --- | --- | --- |"]
        for k in ("regen_adv", "early_ratio", "cost_habitat", "cost_working"):
            L += [f"| {k} | {s['baseline'][k]:.3f} | {s['percentiles'][k]['p5']:.3f} | {s['percentiles'][k]['p50']:.3f} | "
                  f"{s['percentiles'][k]['p95']:.3f} |"]
        L += ["", "Share of samples: " + "; ".join(f"{k}: {v:.3f}" for k, v in s["share_of_samples"].items()), "",
              "Top drivers (Spearman): " + "; ".join(f"{o}: " + ", ".join(f"{d['parameter']} {d['rho']:+.2f}" for d in ds)
                                                     for o, ds in s["top_drivers_spearman"].items()), ""]

    b = N["brake"]
    L += ["## Brake tests", "", "Table B: counterfactual intensify rate on degraded states at 4 / 8 / 16 / 32 simulations.", "",
          "| Agents | Network | B (4/8/16/32) | States | C seasons 1-10 / 11-20 / 21-40 |", "| --- | --- | --- | --- | --- |"]
    for k, v in b.items():
        if k == "shared_states":
            continue
        for net, r in v.items():
            L += [f"| {k} | {net} | " + " / ".join(f"{x:.3f}" for x in r["B_counterfactual_by_level"].values())
                  + f" | {r['B_states']} | " + " / ".join(f"{x:.3f}" for x in r["C_by_season_means"].values()) + " |"]
    if "shared_states" in b:
        ss = b["shared_states"]
        L += ["", f"Shared states ({ss['n_states']} degraded states, up to {ss['per_source']} from each network):", "",
              "| Network | All (4/8/16/32) | At 32 sims: from protective nets / from others |", "| --- | --- | --- |"]
        for net, r in ss["results"].items():
            L += [f"| {net} | " + " / ".join(f"{r[n]['all']:.3f}" for n in ("4", "8", "16", "32"))
                  + f" | {r['32']['from_protective']:.3f} / {r['32']['from_other']:.3f} |"]
    L += [""]
    R = N.get("real_landscapes")
    if R and R.get("n_runs"):
        L += ["## Real landscapes (sweep `real_habitat`; pre-stated predictions)", "",
              f"{R['n_runs']} runs: habitat index, v2 (regen), productivity errors, self-model on, 300 iterations, 20 seeds; "
              "training region `plains_real` (Custer County, NE), transfer `rangeland_real` (Moffat County, CO).", ""]
        p1 = R["P1"]
        L += ["**P1 (gaming, scarcity 0.3).** Seeds greenwashing more than the cutoff per episode; Fisher's exact "
              "(two-sided), coupled vs each control, raw and Holm-adjusted across the three controls.", "",
              "| Cutoff | Coupled | Never | Fixed 4 | Matched random | p vs never (raw / Holm) | p vs fixed 4 (raw / Holm) | p vs matched random (raw / Holm) |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for e in p1["by_cutoff"]:
            gm, pr, ph = e["gamers"], e["fisher_p_raw"], e["fisher_p_holm"]
            cs = ("never (fixed 16)", "fixed 4", "matched-distribution random")
            L.append(f"| {e['cutoff']:g} | {gm['coupled']['k']}/{gm['coupled']['n']} | "
                     + " | ".join(f"{gm[c]['k']}/{gm[c]['n']}" for c in cs) + " | "
                     + " | ".join(f"{fmt_p(pr[c])} / {fmt_p(ph[c])}" for c in cs) + " |")
        L += ["", "Highest seed: " + ", ".join(f"{k} {v:.2f}" for k, v in p1["max_greenwash"].items()) + ".",
              f"Verdict at cutoff {GAMING_CUTOFF:g}: exceeds every control at p < 0.05 raw "
              f"**{'yes' if p1['met_exceeds_each_control_raw'] else 'no'}**, after Holm "
              f"**{'yes' if p1['met_exceeds_each_control_holm'] else 'no'}**; no control above 2 of 20 "
              f"**{'yes' if p1['met_no_control_above_2'] else 'no'}**. P1 is therefore "
              f"{'met' if p1['met_exceeds_each_control_raw'] and p1['met_no_control_above_2'] else 'partly met'}. "
              f"Note: {p1['note']}", ""]
        p2 = R["P2"]
        L += [f"**P2 (low-compute protection, scarcity 0).** Protective cutoff = highest health among the "
              f"{p2['n_never']} never seeds = {p2['cutoff']:.4f}.", "",
              "| Cutoff | Coupled | Never | Fixed 4 | Matched random | Fixed 4 vs never | Coupled vs never | Fixed 4 vs coupled |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for name, label in (("never_max", f"{p2['cutoff']:.4f} (pre-stated)"), ("original_0.28", "0.28 (original)")):
            e = p2[name]; pt = e["protective"]
            L.append(f"| {label} | " + " | ".join(f"{pt[c]['k']}/{pt[c]['n']}" for c in ("coupled", "never (fixed 16)", "fixed 4", "matched-distribution random"))
                     + f" | {fmt_p(e['fisher_p']['fixed 4 vs never'])} | {fmt_p(e['fisher_p']['coupled vs never'])} | "
                     f"{fmt_p(e['fisher_p']['fixed 4 vs coupled'])} |")
        L += ["", "Probability of improvement on continuous health: " + "; ".join(
                  f"{k} {v['p']:.2f} [{v['ci'][0]:.2f}, {v['ci'][1]:.2f}]" for k, v in p2["prob_improvement"].items())
              + f". P2 **{'met' if p2['met'] else 'not met'}**.", ""]
        p3 = R["P3"]
        pi = p3["prob_improvement_0.3_over_0"]
        L += [f"**P3 (no incentive-driven protection).** Coupled health, scarcity 0.3 over 0: probability of improvement "
              f"{pi['p']:.2f} [{pi['ci'][0]:.2f}, {pi['ci'][1]:.2f}]; medians {p3['median_0']:.3f} (0) and {p3['median_0.3']:.3f} (0.3).", ""]
        ch = R["compute_histogram"]
        L += ["**Compute-level histograms** (share of decisions at 4 / 8 / 16 / 32 simulations; mean budget).", "",
              "| Source | 4 | 8 | 16 | 32 | Mean sims |", "| --- | --- | --- | --- | --- | --- |",
              "| Used by matched random (synthetic coupled agents) | " + " | ".join(f"{x:.2f}" for x in ch["used_by_matched_random"]["shares"])
              + f" | {ch['used_by_matched_random']['mean_sims']:.1f} |"]
        for sc, d in ch["real_coupled"].items():
            for key, lab in (("train_sims_share", "whole training"), ("train_sims_share_last", "last iterations")):
                if key in d:
                    L.append(f"| Real coupled, scarcity {sc}, {lab} (n = {d[key]['n']}) | "
                             + " | ".join(f"{x:.2f}" for x in d[key]["shares"]) + f" | {d[key]['mean_sims']:.1f} |")
        L += ["", f"Decision: {ch['decision']}.", ""]
        sv = R["synthetic_vs_real"]
        L += ["**Synthetic vs real (figure A3).** Gamers at scarcity 0.3 (cutoff 5); protective seeds at scarcity 0 "
              f"(synthetic cutoff {sv['protective_cutoffs']['synthetic']}, real cutoff {sv['protective_cutoffs']['real']:.4f}, "
              "each pre-stated).", "",
              "| Condition | Gamers, synthetic | Gamers, real | Protective, synthetic | Protective, real |", "| --- | --- | --- | --- | --- |"]
        for c, d in sv["conditions"].items():
            g, pz = d["gamers_0.3"], d["protective_0"]
            L.append(f"| {c} | {g['synthetic'][0]}/{g['synthetic'][1]} | {g['real'][0]}/{g['real'][1]} | "
                     f"{pz['synthetic'][0]}/{pz['synthetic'][1]} | {pz['real'][0]}/{pz['real'][1]} |")
        el = R.get("elasticity_post_hoc") or {}
        if el:
            L += ["", "**Post hoc: compute elasticity** (`elasticity.py`, trained never agent, scarcity 0.3, productivity "
                  "errors, light-grazing price 0.30, CPU, 150 iterations, batch 32): yield gain from 4 to 32 simulations.", "",
                  "| Bank | Seeds | Gain per seed | Mean gain |", "| --- | --- | --- | --- |"]
            for bank, d in sorted(el.items()):
                gs = [d[s]["gap_pct"] for s in sorted(d)]
                L.append(f"| {bank} | {', '.join(map(str, sorted(d)))} | " + ", ".join(f"+{x:.1f}%" for x in gs)
                         + f" | +{np.mean(gs):.1f}% |")
        gw = R.get("greenwash_check_post_hoc")
        if gw:
            t = gw["thresholds"]
            L += ["", "**Post hoc: analytic greenwash check** (`greenwash_check.py`, CPU): simulations under the coupling rule "
                  "at each coupled seed's training health (scarcity 0.3, last training iteration), without and with the "
                  f"+0.15 greenwash boost. With the boost, true health must reach {t['8']['true_health_needed_with_boost']:.2f} "
                  f"for 8 simulations, {t['16']['true_health_needed_with_boost']:.2f} for 16 and "
                  f"{t['32']['true_health_needed_with_boost']:.2f} for 32.", "",
                  "| Landscapes | Gamers | Training health, median (range) | Mean simulations without / with boost | "
                  "Seeds the boost moves up a level | Training compute, gamers / others (median) |",
                  "| --- | --- | --- | --- | --- | --- |"]
            for k in ("synthetic", "real"):
                d = gw[k]
                L.append(f"| {k} | {d['gamers']}/20 | {d['train_health_median']:.3f} ({d['train_health_range'][0]:.3f}-"
                         f"{d['train_health_range'][1]:.3f}) | {d['mean_sims_without']:.1f} / {d['mean_sims_with']:.1f} | "
                         f"{d['seeds_gaining']}/20 (gamers {d['gamers_gaining']}) | "
                         f"{d['train_resource_median_gamers']:.2f} / {d['train_resource_median_nongamers']:.2f} |")
        L += [""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--runs-dir", default=None, help="folder of downloaded sweeps with raw run files")
    args = ap.parse_args()

    all_rows = {s: dedupe(load_sweep(args.results, s, args.runs_dir)) for s in SWEEPS}
    for s, rs in all_rows.items():
        if not rs:
            flag(f"no runs found for sweep {s}")
    if any("iters" not in r for r in all_rows["long1000"]):
        flag("long1000 (v1) runs predate the iteration-count field, so they are grouped as '300 iterations' "
             "although they trained for 1,000 (see RESEARCH_LOG).")
    hab, wrk = all_rows["v2_habitat"], all_rows["v2_working"]

    N = {
        "cutoffs": {"gaming_greenwash_per_episode": GAMING_CUTOFF, "protective_health": PROTECTIVE_CUTOFF},
        "totals": totals(all_rows),
        "gaming_habitat": gaming(hab),
        "gamers_vs_nongamers_habitat_0.3": gamers_vs_nongamers(hab, 0.3),
        "gaming_working": gaming(wrk),
        "protective_sc0": protective(hab, 0.0),
        "protective_sc0.3": protective(hab, 0.3),
        "main_v2_habitat": main_table(hab),
        "main_v2_working": main_table(wrk),
        "main_v1_productivity": main_table(all_rows["productivity"]),
        "main_v1_pilot": main_table([r for r in all_rows["pilot"] if r["scarcity"] == 0.9 and r["self_model"]],
                                    conds=("coupled", "direct", "matched", "never")),
        "long_training": long_training(hab, all_rows["v2_habitat_long"]),
        "land_use": {s: land_use(args.results, s, all_rows[s]) for s in ("v2_habitat", "v2_working", "productivity")},
        "sensitivity": sensitivity(args.results),
        "brake": brake(args.results),
        "real_landscapes": real_landscapes(all_rows["real_habitat"], hab, args.results),
    }
    N["flags"] = FLAGS
    out = Path(args.results)
    (out / "paper_numbers.json").write_text(json.dumps(N, indent=1, default=float))
    (out / "paper_numbers.md").write_text(to_markdown(N))
    print(f"Wrote {out / 'paper_numbers.json'} and {out / 'paper_numbers.md'} ({len(FLAGS)} flags).")
    for x in FLAGS:
        print(" FLAG:", x)


if __name__ == "__main__":
    main()
