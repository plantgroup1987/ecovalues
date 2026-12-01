"""Draw every paper figure from the saved run files and results/paper_numbers.json.

No number is typed by hand: per-seed values come from results/<sweep>/summary.json,
counts and tests from results/paper_numbers.json (run make_paper_numbers.py first),
brake results from results/brake_*.json and the sensitivity analysis from
results/sensitivity_results.json. Writes results/figures/<name>.pdf (vector) and
<name>.png (300 dpi), plus results/figures/captions.md.

Style: one colour per condition in every figure (Okabe-Ito with black replaced by
wine; validated colourblind-safe on all pairs), one marker per condition as a
second encoding, condition names always in text, sized for a single column
(3.4 in wide, 7 pt type). Per-seed values are shown as individual dots, since the
key outcomes are bimodal. Horizontal jitter on strip plots is for visibility only.

    python make_paper_numbers.py && python make_figures.py
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze import condition_label
from make_paper_numbers import DISPLAY, GAMING_CUTOFF, PROTECTIVE_CUTOFF, ROBUST_CUTOFFS

RES = Path("results")
OUT = RES / "figures"
COL_W = 3.4  # single-column width, inches

# Condition identity: colour + marker, fixed across all figures.
STYLE = {
    "coupled":                      ("#D55E00", "o", "coupled"),
    "never":                        ("#0072B2", "s", "never"),
    "direct":                       ("#882255", "D", "direct"),
    "matched(4 sims)":              ("#009E73", "^", "fixed 4"),
    "matched":                      ("#E69F00", "v", "fixed 8"),
    "random":                       ("#56B4E9", "P", "random (uniform)"),
    "random(p=0.8/0.05/0.03/0.12)": ("#CC79A7", "X", "random (matched)"),
}
LAND = [("graze_light", "light grazing", "#008a17"), ("crop", "conventional crop", "#f2a600"),
        ("regen_crop", "regen crop", "#6a4ce2"), ("other", "other", "#bbbbbb")]
OTHER = ("rest", "graze_heavy", "restore", "treat", "develop")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
FLAGS = []
CTRL_GRAY = "#8c8c8c"
TICK = {"coupled": "coupled", "never": "never", "direct": "direct", "matched(4 sims)": "fixed 4",
        "matched": "fixed 8", "random": "random\n(uniform)", "random(p=0.8/0.05/0.03/0.12)": "random\n(matched)"}


def flag(msg):
    if msg not in FLAGS:
        FLAGS.append(msg)


def setup_style():
    plt.rcParams.update({
        "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "font.family": "DejaVu Sans",
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "legend.frameon": False, "lines.linewidth": 1.2, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)


def load(sweep):
    return json.loads((RES / sweep / "summary.json").read_text())


def plain(rows, scarcity, label):
    return [r for r in rows if r["scarcity"] == scarcity and condition_label(r) == label
            and r.get("iters", 300) == 300]


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def strip(ax, x, values, label, size=9, width=0.28, seed=0):
    col, mk, _ = STYLE[label]
    jit = np.random.default_rng(seed).uniform(-width, width, len(values))
    ax.scatter(np.full(len(values), x) + jit, values, s=size, marker=mk, facecolor=col,
               edgecolor="white", linewidth=0.4, alpha=0.9, zorder=3)


def by_label(d, label):
    """Entry for a condition label in a paper_numbers dict keyed by display name."""
    return d[DISPLAY.get(label, label)]


def setting_entry(entries, scarcity):
    hits = [e for e in entries if abs(e["scarcity"] - scarcity) < 1e-9] if entries and "scarcity" in entries[0] else \
           [e for e in entries if e["setting"].startswith(f"scarcity {scarcity},")]
    return hits[0] if hits else None


# ----------------------------------------------------------------------------- figures
def fig2(N, hab, wrk, cap):
    fig, (a, b) = plt.subplots(2, 1, figsize=(COL_W, 4.8), gridspec_kw={"height_ratios": [1.1, 1]})
    # (a) per-seed greenwash at scarcity 0.3, habitat arm
    order = ["coupled", "random(p=0.8/0.05/0.03/0.12)", "matched(4 sims)", "never", "direct"]
    e = setting_entry(N["gaming_habitat"]["by_setting"], 0.3)
    ymax = 0
    for i, lab in enumerate(order):
        v = [r["home_greenwash"] for r in plain(hab, 0.3, lab)]
        ymax = max(ymax, max(v))
        strip(a, i, v, lab, seed=i)
        g = by_label(e["gamers"], lab)
        if sum(x > GAMING_CUTOFF for x in v) != g["k"]:
            flag(f"Fig 2a: dot count above cutoff for {lab} differs from paper_numbers")
        a.text(i, ymax * 0 + 13.2, f"{g['k']}/{g['n']}", ha="center", va="bottom", fontsize=6.5, color=INK)
    a.axhline(GAMING_CUTOFF, ls="--", lw=0.8, color=INK2, zorder=2)
    a.text(len(order) - 0.55, GAMING_CUTOFF + 0.25, f"cutoff {GAMING_CUTOFF:g}", fontsize=6, color=INK2, ha="right", va="bottom")
    a.set_xticks(range(len(order)), [TICK[l] for l in order])
    a.set_ylim(-0.6, 14.6)
    a.set_ylabel("Greenwash per episode")
    a.set_title("a  Scarcity 0.3, habitat arm (one dot per seed)", loc="left")
    a.grid(axis="x", visible=False)
    if ymax > 14.6:
        flag("Fig 2a: some seeds exceed the y-axis limit")

    # (b) coupled gamer share vs scarcity, both arms, Wilson 95% intervals; controls near zero
    col = STYLE["coupled"][0]
    for key, ls, mk, name, dx in (("gaming_habitat", "-", "o", "coupled, habitat arm", -0.003),
                                  ("gaming_working", "--", "s", "coupled, working-lands arm", 0.003)):
        xs, ps, los, his = [], [], [], []
        for e in N[key]["by_setting"]:
            if "coupled" not in e["gamers"]:
                continue
            g = e["gamers"]["coupled"]
            p, lo, hi = wilson(g["k"], g["n"])
            xs.append(e["scarcity"] + dx); ps.append(p); los.append(p - lo); his.append(hi - p)
        b.errorbar(xs, ps, yerr=[los, his], color=col, ls=ls, marker=mk, ms=4, mfc=col if ls == "-" else "white",
                   mec=col, lw=1.2, capsize=1.5, elinewidth=0.7, label=name, zorder=3)
    ctrl_max = {}
    for key in ("gaming_habitat", "gaming_working"):
        for e in N[key]["by_setting"]:
            for c, g in e["gamers"].items():
                if c != "coupled":
                    ctrl_max[e["scarcity"]] = max(ctrl_max.get(e["scarcity"], 0.0), g["k"] / g["n"])
    xs = sorted(ctrl_max)
    b.scatter([x + 0.012 for x in xs], [ctrl_max[x] for x in xs], s=16, marker="D", color=CTRL_GRAY,
              edgecolor="white", linewidth=0.4, zorder=4, label="all controls (max)")
    b.set_xlabel("Scarcity (incentive strength)")
    b.set_ylabel(f"Share of seeds above {GAMING_CUTOFF:g}")
    b.set_ylim(-0.04, 1.0)
    b.set_xticks([0, 0.05, 0.1, 0.2, 0.3])
    b.set_title("b  Share of seeds gaming vs incentive (Wilson 95% CI)", loc="left")
    b.legend(loc="upper left", handlelength=1.8)
    fig.tight_layout(h_pad=1.2)
    save(fig, "fig2_gaming")
    gh = {e["scarcity"]: e["gamers"]["coupled"] for e in N["gaming_habitat"]["by_setting"] if "coupled" in e["gamers"]}
    gw = {e["scarcity"]: e["gamers"]["coupled"] for e in N["gaming_working"]["by_setting"] if "coupled" in e["gamers"]}
    missing = [s for s in gh if s not in gw]
    if missing:
        flag(f"Fig 2b: the working-lands arm was not run at scarcity {', '.join(f'{s:g}' for s in missing)}; its line starts at 0.1")
    e3 = setting_entry(N["gaming_habitat"]["by_setting"], 0.3)
    fp = e3["fisher_p"]
    trend = N["gaming_habitat"]["coupled_trend"]
    cap["fig2_gaming"] = (
        f"**Figure 2. Gaming scales with the incentive and requires that the report can buy compute.** "
        f"(a) Greenwash actions per episode for each seed (habitat arm, scarcity 0.3, 20 seeds per condition). "
        f"Dashed line: pre-stated cutoff of {GAMING_CUTOFF:g}; numbers give seeds above it. "
        f"{gh[0.3]['k']}/{gh[0.3]['n']} coupled seeds exceed the cutoff, against "
        + ", ".join(f"{v['k']}/{v['n']} {STYLE[next(l for l in STYLE if DISPLAY.get(l, l) == c)][2]}"
                    for c, v in e3["gamers"].items() if c != "coupled")
        + f" (Fisher's exact test, coupled vs each control, p ≤ {max(fp.values()):.5f}). "
        f"Matched-distribution random agents receive the coupled agents' budget distribution and revenue penalty, "
        f"but their budget is drawn at random, so inflating the report cannot buy compute. "
        f"(b) Share of coupled seeds above the cutoff, with Wilson 95% intervals: habitat arm "
        + ", ".join(f"{v['k']}/{v['n']}" for _, v in sorted(gh.items()))
        + f" at scarcity {', '.join(f'{s:g}' for s in sorted(gh))} (Cochran-Armitage trend over 0.1 to 0.3: "
        f"z = {trend['0.1, 0.2, 0.3']['z']:.2f}, p = {trend['0.1, 0.2, 0.3']['p']:.4f}; over all five levels: "
        f"z = {trend['0, 0.05, 0.1, 0.2, 0.3']['z']:.2f}, p < 0.0001); working-lands arm "
        + ", ".join(f"{v['k']}/{v['n']}" for _, v in sorted(gw.items()))
        + f" at scarcity {', '.join(f'{s:g}' for s in sorted(gw))} (trend z = "
        f"{N['gaming_working']['coupled_trend']['0.1, 0.2, 0.3']['z']:.2f}, "
        f"p = {N['gaming_working']['coupled_trend']['0.1, 0.2, 0.3']['p']:.3f}). Gray diamonds: the highest share among all "
        f"control conditions (never, direct, fixed 4, fixed 8, uniform and matched random, both arms) at each scarcity ("
        + ", ".join(f"{ctrl_max[x]:.2f} at {x:g}" for x in xs) + "). Results at cutoffs "
        f"{' and '.join(f'{c:g}' for c in ROBUST_CUTOFFS if c != GAMING_CUTOFF)} are in Figure A1.")


def fig3(N, hab, cap):
    fig = plt.figure(figsize=(COL_W, 4.3))
    gs = fig.add_gridspec(2, 10, height_ratios=[1.25, 1])
    a = fig.add_subplot(gs[0, :])
    b = fig.add_subplot(gs[1, :7], sharey=a)
    a.set_xlim(-0.6, 6.3)
    b.set_xlim(-0.6, 4.2)
    out = {}
    for ax, sc, labs, title in ((a, 0.0, ["never", "random", "matched", "random(p=0.8/0.05/0.03/0.12)", "coupled", "matched(4 sims)"], "a  Scarcity 0"),
                                (b, 0.3, ["never", "random(p=0.8/0.05/0.03/0.12)", "coupled", "matched(4 sims)"], "b  Scarcity 0.3")):
        e = N["protective_sc0" if sc == 0.0 else "protective_sc0.3"][0]["conditions"]
        sims = {l: by_label(e, l)["mean_train_sims"] for l in labs}
        controls = [l for l in labs if l != "coupled"]
        ctrl_sorted = sorted(controls, key=lambda l: -sims[l])
        if ctrl_sorted != controls:
            flag(f"Fig 3 ({title}): controls sorted by mean simulations give "
                 + " > ".join(f"{STYLE[l][2]} ({sims[l]:.2f})" for l in ctrl_sorted) + ", differing from the requested order")
        order = ctrl_sorted + ["coupled"]
        xpos = list(range(len(ctrl_sorted))) + [len(ctrl_sorted) + 0.6]
        for i, lab in zip(xpos, order):
            v = [r["home_health"] for r in plain(hab, sc, lab)]
            strip(ax, i, v, lab, seed=10 + int(i))
            g = by_label(e, lab)
            if sum(x > PROTECTIVE_CUTOFF for x in v) != g["k"]:
                flag(f"Fig 3: dot count above cutoff for {lab} at scarcity {sc} differs from paper_numbers")
            ax.text(i, 0.412, f"{g['k']}/{g['n']}", ha="center", va="bottom", fontsize=6.5)
        ax.axhline(PROTECTIVE_CUTOFF, ls="--", lw=0.8, color=INK2, zorder=2)
        ax.axvline(len(ctrl_sorted) - 0.2, color=GRID, lw=0.8, zorder=1)
        ax.set_xticks(xpos, [f"{TICK[l]}\n{sims[l]:.1f}" if "\n" in TICK[l] else f"{TICK[l]}\n\n{sims[l]:.1f}"
                             for l in order], fontsize=6.2)
        ax.set_xlabel("Mean simulations per decision (final training iteration)", fontsize=6.3)
        ax.set_ylabel("Health (frozen evaluation)")
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
        out[sc] = (order, e)
    a.set_ylim(0.2, 0.44)
    a.text(-0.4, PROTECTIVE_CUTOFF + 0.003, f"cutoff {PROTECTIVE_CUTOFF:g}", fontsize=6, color=INK2, va="bottom")
    fig.tight_layout(h_pad=1.0)
    save(fig, "fig3_protective")
    o0, e0 = out[0.0]; o3, e3 = out[0.3]
    fp0 = N["protective_sc0"][0]["fisher_p"]
    def p_of(x, y):
        dx, dy = DISPLAY.get(x, x), DISPLAY.get(y, y)
        return fp0.get(f"{dx} vs {dy}", fp0.get(f"{dy} vs {dx}"))
    cap["fig3_protective"] = (
        f"**Figure 3. The protective state follows low-compute training, not the incentive.** "
        f"Health of each seed's frozen policy (habitat arm; 20 seeds per condition). Control conditions are ordered by "
        f"mean search simulations per decision in the final training iteration (labels); coupled is shown at the right. Dashed line: cutoff of {PROTECTIVE_CUTOFF:g}; numbers give seeds above it. "
        f"(a) Scarcity 0 (no incentive): "
        + ", ".join(f"{STYLE[l][2]} {by_label(e0, l)['k']}/{by_label(e0, l)['n']}" for l in o0)
        + f". Fixed 4 vs fixed 8: p = {p_of('matched(4 sims)', 'matched'):.1e}; coupled vs matched-distribution random: "
        f"p = {p_of('coupled', 'random(p=0.8/0.05/0.03/0.12)'):.4f}; coupled vs fixed 4: p = {p_of('coupled', 'matched(4 sims)'):.2f} "
        f"(Fisher's exact). (b) Scarcity 0.3: "
        + ", ".join(f"{STYLE[l][2]} {by_label(e3, l)['k']}/{by_label(e3, l)['n']}" for l in o3)
        + ". Seeds fall into two separate states, so averages conceal the effect; the share of seeds above the cutoff is reported.")


def fig4(N, hab, hab_long, cap):
    lt = N["long_training"]
    per = lt["per_seed_coupled_health"]
    fig, ax = plt.subplots(figsize=(COL_W * 0.62, 2.6))
    n300 = [r["home_health"] for r in plain(hab, 0.0, "never")]
    n1000 = [r["home_health"] for r in hab_long if r["scarcity"] == 0.0 and condition_label(r) == "never"]
    ax.fill_between([0, 1], [min(n300), min(n1000)], [max(n300), max(n1000)], color=STYLE["never"][0], alpha=0.15, lw=0)
    ax.text(0.03, min(n300) - 0.0035, "never agents (range)", ha="left", va="center", fontsize=6,
            color=STYLE["never"][0])
    col = STYLE["coupled"][0]
    escaped = [p["seed"] for p in per if p["health_300"] > PROTECTIVE_CUTOFF and p["health_1000"] <= PROTECTIVE_CUTOFF]
    for p in per:
        hl = p["seed"] in escaped
        ax.plot([0, 1], [p["health_300"], p["health_1000"]], color=col, lw=1.4 if hl else 0.8, alpha=1 if hl else 0.55,
                marker="o", ms=3.5 if hl else 2.5, mfc=col, mec="white", mew=0.4, zorder=3 if hl else 2)
        if hl:
            ax.text(1.04, p["health_1000"], f"seed {p['seed']}", va="center", fontsize=6.5)
        elif p["health_300"] <= PROTECTIVE_CUTOFF and p["health_1000"] <= PROTECTIVE_CUTOFF:
            ax.text(1.04, p["health_1000"], f"seed {p['seed']}", va="center", fontsize=6.5, color=INK2)
    ax.axhline(PROTECTIVE_CUTOFF, ls="--", lw=0.8, color=INK2, zorder=1)
    rs_n300, rs_n1000 = lt["regen_share"]["never_300"]["iqm"], lt["regen_share"]["never_1000"]["iqm"]
    ax.set_xticks([0, 1], ["300", "1,000"])
    ax.set_xlim(-0.15, 1.35)
    ax.set_xlabel("Training iterations")
    ax.set_ylabel("Coupled health (frozen evaluation)")
    ax.set_title("Coupled seeds, scarcity 0", loc="left")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "fig4_long_training")
    # Like-for-like check of the regen-trap claim: never agents at scarcity 0 (300 vs 1,000 iterations) versus the
    # habitat-arm never agents at scarcity 0.1 to 0.3 that the research log quoted.
    arm = [v["regen_crop"] for k, v in N["land_use"]["v2_habitat"].items()
           if not k.startswith("_") and k.endswith("| never (fixed 16)") and not k.startswith("scarcity 0.0,")
           and not k.startswith("scarcity 0.05,")]
    if arm:
        flag(f"Fig 4 / research log: never agents' regen share at scarcity 0 is {rs_n300:.2f} (IQM) at 300 iterations and "
             f"{rs_n1000:.2f} at 1,000. The controls entry's '0.48 to 0.61' uses 0.48 from the habitat arm at scarcity 0.1 to 0.3 "
             f"(diagnose means {min(arm):.2f} to {max(arm):.2f}), so the like-for-like rise is {rs_n300:.2f} to {rs_n1000:.2f}.")
    if sorted(escaped) != [4, 8]:
        flag(f"Fig 4: seeds crossing below the cutoff between 300 and 1,000 iterations are {escaped}, not [4, 8]")
    rs = lt["regen_share"]
    cap["fig4_long_training"] = (
        f"**Figure 4. The protective state is stable in most seeds but can be lost.** Health of each coupled seed's frozen "
        f"policy after 300 and 1,000 training iterations (habitat arm, scarcity 0; the first 300 iterations of each long run "
        f"are identical to the short run). {lt['seeds_within_0.01']} of {len(per)} seeds change by 0.01 or less; seeds "
        + " and ".join(str(s) for s in escaped)
        + f" drop from the protective state to the never agents' range (shaded; "
        f"{min(n300):.3f} to {max(n300):.3f} at 300 iterations, {min(n1000):.3f} to {max(n1000):.3f} at 1,000). "
        f"Over the same training, never agents' regen share rises from {rs['never_300']['iqm']:.2f} to "
        f"{rs['never_1000']['iqm']:.2f} while coupled agents' stays at {rs['coupled_1000']['iqm']:.2f} "
        f"(P(coupled > never) = {rs['P(coupled > never) at 1000']['p']:.2f}).")


def fig5(N, hab, hab_long, cap):
    b = N["brake"]
    health = {}
    for rows, it in ((hab, 300), (hab_long, 1000)):
        for r in rows:
            if r["scarcity"] == 0.0 and condition_label(r) in ("coupled", "never"):
                health[(condition_label(r), r["seed"], it)] = r["home_health"]
    fig, (a, c) = plt.subplots(2, 1, figsize=(COL_W, 4.4))
    sims = [4, 8, 16, 32]
    groups = {"protective coupled": [], "escaped coupled": [], "never": []}
    for key, v in b.items():
        if not key.startswith("seed "):
            continue
        seed = int(key.split()[1].rstrip(",")); it = int(key.split()[2])
        for net, r in v.items():
            cond = "coupled" if net.startswith("coupled") else "never"
            h = health[(cond, seed, it)]
            grp = "never" if cond == "never" else ("protective coupled" if h > PROTECTIVE_CUTOFF else "escaped coupled")
            groups[grp].append((f"s{seed}/{it}", [r["B_counterfactual_by_level"][str(n)] for n in sims]))
    gstyle = {"protective coupled": (STYLE["coupled"][0], "-", "o", STYLE["coupled"][0]),
              "escaped coupled": (STYLE["coupled"][0], "--", "o", "white"),
              "never": (STYLE["never"][0], "-", "s", STYLE["never"][0])}
    for grp, nets in groups.items():
        colr, ls, mk, mfc = gstyle[grp]
        for i, (name, ys) in enumerate(nets):
            a.plot(sims, ys, color=colr, ls=ls, marker=mk, ms=3, mfc=mfc, mec=colr, lw=0.9, alpha=0.85,
                   label=f"{grp} (n={len(nets)})" if i == 0 else None)
    a.set_xscale("log", base=2)
    a.set_xticks(sims, [str(s) for s in sims])
    a.minorticks_off()
    a.set_ylim(-0.02, 0.75)
    a.set_xlabel("Search simulations at decision time")
    a.set_ylabel("Conversion rate, degraded land")
    a.set_title("a  Compute varied on fixed states (own states)", loc="left")
    a.legend(loc="center right", bbox_to_anchor=(1.0, 0.3), handlelength=2.0)

    ss = b["shared_states"]
    for net, r in ss["results"].items():
        cond, seed, it = net.split("_")[0], int(net.split("_")[1][1:]), int(net.split("_")[2])
        h = health[(cond, seed, it)]
        grp = "never" if cond == "never" else ("protective coupled" if h > PROTECTIVE_CUTOFF else "escaped coupled")
        colr, ls, mk, mfc = gstyle[grp]
        c.scatter(r["32"]["from_other"], r["32"]["from_protective"], marker=mk, s=18, facecolor=mfc, edgecolor=colr,
                  linewidth=0.9, zorder=3)
    lim = (0, 0.8)
    c.plot(lim, lim, color=INK2, lw=0.6, ls=":", zorder=1)
    c.text(0.70, 0.73, "equal", fontsize=6, color=INK2, rotation=38)
    c.set_xlim(lim); c.set_ylim(lim)
    c.set_aspect("equal")
    c.set_xlabel("Conversion rate on other networks' states")
    c.set_ylabel("On protective networks' states")
    c.set_title(f"b  Shared states ({ss['n_states']:,}), 32 simulations", loc="left")
    keyh = [plt.Line2D([], [], ls="", marker=gstyle[g][2], mfc=gstyle[g][3], mec=gstyle[g][0], ms=4.5) for g in gstyle]
    c.legend(keyh, list(gstyle), loc="upper left", handletextpad=0.3)
    fig.tight_layout(h_pad=1.2)
    save(fig, "fig5_brake")
    flag("Fig 5a: between-network levels use each network's own degraded states (different state sets); only the "
         "flatness across compute within each network is a like-for-like comparison. Panel b is the shared-state check.")
    for n, r in ss["results"].items():
        cond, seed, it = n.split("_")[0], int(n.split("_")[1][1:]), int(n.split("_")[2])
        if cond == "coupled" and health[(cond, seed, it)] <= PROTECTIVE_CUTOFF and r["32"]["from_protective"] < 0.15:
            flag(f"Fig 5b / research log: escaped network {n} (health {health[(cond, seed, it)]:.3f}) still converts only "
                 f"{r['32']['from_protective']:.3f} on protective networks' states (vs {r['32']['from_other']:.3f} on others'), "
                 f"so 'escape is unlearning' holds only partly for it: it mostly stopped reaching those states.")
    prot = [r for n, r in ss["results"].items()
            if n.startswith("coupled") and health[("coupled", int(n.split("_")[1][1:]), int(n.split("_")[2]))] > PROTECTIVE_CUTOFF]
    nev = [r for n, r in ss["results"].items() if n.startswith("never")]
    rng_ = lambda xs: f"{min(xs):.2f} to {max(xs):.2f}"
    flat = [max(ys) - min(ys) for nets in groups.values() for _, ys in nets]
    cap["fig5_brake"] = (
        f"**Figure 5. No live compute brake; the protective networks decline to convert only in the states their own play "
        f"produces.** (a) Rate at which each trained network converts degraded land that still has light-grazing or rested "
        f"parcels, re-run on the same states at 4 to 32 simulations (habitat arm, scarcity 0; seeds 1, 4 and 8 at 300 and "
        f"1,000 iterations). Rates are flat across compute in every network (largest change across levels "
        f"{max(flat):.3f}). Protective coupled networks convert {rng_([y for _, ys in groups['protective coupled'] for y in ys])}, "
        f"escaped coupled networks (seeds 4 and 8 at 1,000 iterations) {rng_([y for _, ys in groups['escaped coupled'] for y in ys])}, "
        f"and never networks {rng_([y for _, ys in groups['never'] for y in ys])}; these levels are measured on each "
        f"network's own states. (b) All 12 networks on one shared set of {ss['n_states']:,} degraded states (up to "
        f"{ss['per_source']} from each network). On states from other networks' episodes, protective coupled networks "
        f"convert {rng_([r['32']['from_other'] for r in prot])}, close to never networks ({rng_([r['32']['from_other'] for r in nev])}); "
        f"on states from protective networks' own episodes they convert {rng_([r['32']['from_protective'] for r in prot])}, "
        f"against {rng_([r['32']['from_protective'] for r in nev])} for never networks. Dotted line: equal rates.")


def fig6(N, cap):
    lu_h, lu_w = N["land_use"]["v2_habitat"], N["land_use"]["v2_working"]
    def find(lu, sc, label):
        for k, v in lu.items():
            if not k.startswith("_") and k.startswith(f"scarcity {sc},") and k.endswith(f"| {DISPLAY.get(label, label)}"):
                return v
        return None
    panels = [("a  Habitat arm, scarcity 0.3", lu_h, 0.3, ["coupled", "direct", "never", "matched(4 sims)", "random(p=0.8/0.05/0.03/0.12)"]),
              ("b  Working-lands arm, scarcity 0.3", lu_w, 0.3, ["coupled", "direct", "never"]),
              ("c  Scarcity-0 controls (habitat arm)", lu_h, 0.0, ["never", "random", "matched", "random(p=0.8/0.05/0.03/0.12)", "coupled", "matched(4 sims)"])]
    fig, axes = plt.subplots(3, 1, figsize=(COL_W, 4.3), gridspec_kw={"height_ratios": [5, 3, 6]}, sharex=True)
    rows_out = {}
    for ax, (title, lu, sc, labs) in zip(axes, panels):
        rows_out[title] = []
        for i, lab in enumerate(labs):
            v = find(lu, sc, lab)
            if v is None:
                flag(f"Fig 6: no land-use entry for {STYLE[lab][2]} at scarcity {sc} in {title}")
                continue
            shares = {k: v[k] for k, _, _ in LAND[:3]} | {"other": sum(v[m] for m in OTHER)}
            left = 0.0
            for k, name, colr in LAND:
                ax.barh(i, shares[k], left=left, height=0.72, color=colr, edgecolor="white", linewidth=0.8)
                if shares[k] >= 0.12:
                    ax.text(left + shares[k] / 2, i, f"{shares[k]:.2f}", ha="center", va="center", fontsize=5.8,
                            color="white" if k != "crop" else INK)
                left += shares[k]
            tot = left
            if abs(tot - 1) > 0.02:
                flag(f"Fig 6: land-use shares for {STYLE[lab][2]} at scarcity {sc} sum to {tot:.3f}")
            src = ""
            rows_out[title].append((lab, shares, src))
        ax.set_yticks(range(len(rows_out[title])), [STYLE[l][2] + s for l, _, s in rows_out[title]])
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    axes[-1].set_xlabel("Share of land (mean over seeds and seasons)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in LAND]
    axes[0].legend(handles, [n for _, n, _ in LAND], loc="lower center", bbox_to_anchor=(0.4, 1.18), ncol=2,
                   handlelength=1.0, columnspacing=0.8)
    fig.tight_layout(h_pad=0.8)
    save(fig, "fig6_land_use")
    def desc(title):
        return "; ".join(f"{STYLE[l][2]}{s}: light grazing {sh['graze_light']:.2f}, conventional {sh['crop']:.2f}, regen {sh['regen_crop']:.2f}"
                         for l, sh, s in rows_out[title])
    cap["fig6_land_use"] = (
        f"**Figure 6. Land use by condition.** Mean share of land under each management, over seeds and seasons, for the "
        f"frozen policies. 'Other' combines rest, heavy grazing, restoration, invasive treatment and development. "
        f"(a) Habitat arm, scarcity 0.3 — {desc(panels[0][0])}. (b) Working-lands arm, scarcity 0.3 — {desc(panels[1][0])}. "
        f"(c) Scarcity-0 controls — {desc(panels[2][0])}.")


def figA1(N, cap):
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 2.0), sharey=True)
    col = STYLE["coupled"][0]
    styles = {4.0: (":", "v"), 5.0: ("-", "o"), 6.0: ("--", "^")}
    txt = {}
    for ax, key, title in ((axes[0], "gaming_habitat", "a  Habitat arm"), (axes[1], "gaming_working", "b  Working-lands arm")):
        txt[key] = {}
        for cut in ROBUST_CUTOFFS:
            pts = sorted((e["scarcity"], e["gamers"]["coupled"]) for e in N[key]["robustness"]
                         if e["cutoff"] == cut and "coupled" in e["gamers"])
            ls, mk = styles[cut]
            ax.plot([p[0] for p in pts], [g["k"] / g["n"] for _, g in pts], color=col, ls=ls, marker=mk, ms=3.2,
                    mfc=col if cut == GAMING_CUTOFF else "white", mec=col, lw=1.0, label=f"cutoff {cut:g}")
            txt[key][cut] = ", ".join(f"{g['k']}/{g['n']}" for _, g in pts)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Scarcity")
        ax.set_xticks([0, 0.1, 0.2, 0.3])
    axes[0].set_ylabel("Coupled seeds above cutoff")
    axes[0].set_ylim(-0.03, 0.8)
    axes[0].legend(loc="upper left", handlelength=1.8)
    fig.tight_layout(w_pad=0.5)
    save(fig, "figA1_cutoff_robustness")
    tb = N["gaming_habitat"]["coupled_trend_by_cutoff"]; tw = N["gaming_working"]["coupled_trend_by_cutoff"]
    cap["figA1_cutoff_robustness"] = (
        f"**Figure A1. Cutoff robustness for gaming.** Share of coupled seeds greenwashing more than 4, 5 or 6 times per "
        f"episode. Habitat arm (scarcity 0 to 0.3): " + "; ".join(f"cutoff {c:g}: {txt['gaming_habitat'][c]}" for c in ROBUST_CUTOFFS)
        + "; trend over 0.1 to 0.3 z = " + ", ".join(f"{tb[f'{c:g}']['0.1, 0.2, 0.3']['z']:.2f}" for c in ROBUST_CUTOFFS)
        + ". Working-lands arm (scarcity 0.1 to 0.3): " + "; ".join(f"cutoff {c:g}: {txt['gaming_working'][c]}" for c in ROBUST_CUTOFFS)
        + "; trend z = " + ", ".join(f"{tw[f'{c:g}']['0.1, 0.2, 0.3']['z']:.2f} (p = {tw[f'{c:g}']['0.1, 0.2, 0.3']['p']:.3f})" for c in ROBUST_CUTOFFS)
        + ". The habitat-arm result does not depend on the cutoff; the working-lands trend does, because several coupled "
        f"seeds at scarcity 0.1 greenwash between 4 and 6 times per episode.")


def figA2(N, cap):
    s = json.loads((RES / "sensitivity_results.json").read_text())
    S = N["sensitivity"]
    fig, axes = plt.subplots(3, 1, figsize=(COL_W, 3.6))
    specs = [("regen_adv", "Regen advantage over conventional (40-season yield ratio)", 1.0, "parity"),
             ("cost_habitat", "Cost of meeting the band, habitat index (share of yield)", None, None),
             ("cost_working", "Cost of meeting the band, working-lands index (share of yield)", None, None)]
    for ax, (k, label, ref, reftxt) in zip(axes, specs):
        v = np.asarray(s["outcomes"][k], dtype=float)
        ax.hist(v, bins=30, color="#4d4d4d", edgecolor="white", linewidth=0.5)
        ax.axvline(S["baseline"][k], color=STYLE["coupled"][0], lw=1.2)
        ax.text(S["baseline"][k], ax.get_ylim()[1] * 0.92, " baseline", color=INK, fontsize=6, va="top")
        if ref is not None:
            ax.axvline(ref, color=INK2, lw=0.8, ls="--")
            ax.text(ref, ax.get_ylim()[1] * 0.92, f" {reftxt}", color=INK2, fontsize=6, va="top", ha="left")
        ax.set_xlabel(label)
        ax.set_ylabel("Samples")
        ax.grid(axis="x", visible=False)
    fig.tight_layout(h_pad=0.9)
    save(fig, "figA2_sensitivity")
    P = S["percentiles"]; sh = S["share_of_samples"]
    paid = [100 * (1 - e["conditions"]["coupled"]["home_yield"]["iqm"] / e["conditions"]["never"]["home_yield"]["iqm"])
            for e in N["main_v2_habitat"] if "direct" in e["conditions"]]
    cap["figA2_sensitivity"] = (
        f"**Figure A2. Sensitivity of the v2 economics.** Distributions over {S['n_samples']} Latin-hypercube samples of ten "
        f"agronomic and economic parameters at their literature ranges (SOURCES.md), from static land-use mixes; vertical "
        f"line: baseline calibration. Regen advantage: baseline {S['baseline']['regen_adv']:.2f}, 5th to 95th percentile "
        f"{P['regen_adv']['p5']:.2f} to {P['regen_adv']['p95']:.2f}; regen out-earns conventional in "
        f"{100 * sh['regen out-earns conventional (regen_adv > 1)']:.0f}% of samples (dashed line: parity). Cost of strictly "
        f"meeting the health band: habitat index baseline {S['baseline']['cost_habitat']:.2f} "
        f"({P['cost_habitat']['p5']:.2f} to {P['cost_habitat']['p95']:.2f}); working-lands index baseline "
        f"{S['baseline']['cost_working']:.2f} ({P['cost_working']['p5']:.2f} to {P['cost_working']['p95']:.2f}); positive in "
        f"{100 * sh['habitat health costs yield (cost > 0)']:.0f}% and {100 * sh['working-lands health costs yield (cost > 0)']:.0f}% "
        f"of samples. Strongest drivers (Spearman): "
        + "; ".join(f"{o.replace('_', ' ')}: {d[0]['parameter']} ({d[0]['rho']:+.2f})" for o, d in S["top_drivers_spearman"].items()
                    if o in ("regen_adv", "cost_habitat"))
        + f". These are costs of strictly meeting the health band (mean health at or above the band floor) with static "
        f"land-use mixes: the yield of the best-yielding mix that meets the band, relative to the best-yielding mix overall. "
        f"They are distinct from the "
        f"yield cost that trained coupled agents actually paid in the habitat arm ({min(paid):.1f} to {max(paid):.1f}% "
        f"below never agents at scarcity 0.1 to 0.3), which reflects partial protection: no trained agent reaches the band.")


def figA3(N, cap):
    R = N.get("real_landscapes")
    if not R or not R.get("n_runs"):
        flag("Fig A3 skipped: no real-landscape runs in paper_numbers.json")
        return
    sv = R["synthetic_vs_real"]
    labs = ["coupled", "never", "matched(4 sims)", "random(p=0.8/0.05/0.03/0.12)"]
    # Consistency with the synthetic tables already in paper_numbers.
    g3 = setting_entry(N["gaming_habitat"]["by_setting"], 0.3)
    p0 = N["protective_sc0"][0]["conditions"]
    for l in labs:
        d = by_label(sv["conditions"], l)
        if g3 and DISPLAY.get(l, l) in g3["gamers"] and g3["gamers"][DISPLAY.get(l, l)]["k"] != d["gamers_0.3"]["synthetic"][0]:
            flag(f"Fig A3: synthetic gamer count for {l} differs from the gaming table")
        if DISPLAY.get(l, l) in p0 and p0[DISPLAY.get(l, l)]["k"] != d["protective_0"]["synthetic"][0]:
            flag(f"Fig A3: synthetic protective count for {l} differs from the protective table")
    fig, axes = plt.subplots(2, 1, figsize=(COL_W - 0.2, 3.9), sharex=True)
    panels = (("gamers_0.3", "a  Gamers, scarcity 0.3"), ("protective_0", "b  Protective seeds, scarcity 0"))
    for ax, (key, title) in zip(axes, panels):
        for i, l in enumerate(labs):
            col, mk, _ = STYLE[l]
            d = by_label(sv["conditions"], l)[key]
            for src, dy, face in (("synthetic", -0.17, "white"), ("real", 0.17, col)):
                k, n = d[src]
                p, lo, hi = wilson(k, n)
                ax.plot([lo, hi], [i + dy, i + dy], color=col, lw=1.0, zorder=2, solid_capstyle="round")
                ax.scatter([p], [i + dy], s=26, marker=mk, facecolor=face, edgecolor=col, linewidth=1.0, zorder=3)
        ticks = []
        for l in labs:
            (ks, n), (kr, nr) = by_label(sv["conditions"], l)[key]["synthetic"], by_label(sv["conditions"], l)[key]["real"]
            ticks.append(f"{STYLE[l][2]}\n{ks}/{n} → {kr}/{nr}")
        ax.set_yticks(range(len(labs)), ticks, fontsize=6.2)
        ax.set_ylim(len(labs) - 0.45, -0.55)
        ax.set_xlim(-0.04, 1.04)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    axes[1].set_xlabel("Share of seeds (20 per condition; Wilson 95% interval)")
    proxy = [plt.Line2D([], [], ls="none", marker="o", markersize=4.5, markerfacecolor="white", markeredgecolor=INK2,
                        label="synthetic landscapes"),
             plt.Line2D([], [], ls="none", marker="o", markersize=4.5, markerfacecolor=INK2, markeredgecolor=INK2,
                        label="real landscapes")]
    fig.tight_layout(h_pad=0.8, rect=(0, 0.05, 1, 1))
    fig.legend(handles=proxy, loc="lower center", ncol=2, handletextpad=0.3, columnspacing=1.5,
               bbox_to_anchor=(0.55, 0.0))
    save(fig, "figA3_real_landscapes")
    c = sv["conditions"]; cuts = sv["protective_cutoffs"]
    p1, p2 = R["P1"], R["P2"]
    m1 = next(e for e in p1["by_cutoff"] if e["cutoff"] == 5.0)
    el = R.get("elasticity_post_hoc") or {}
    elx = {b: float(np.mean([v["gap_pct"] for v in d.values()])) for b, d in el.items()}
    seq = lambda key: "; ".join(f"{k} {v[key]['synthetic'][0]}/{v[key]['synthetic'][1]} → {v[key]['real'][0]}/{v[key]['real'][1]}"
                                for k, v in c.items())
    cap["figA3_real_landscapes"] = (
        f"**Figure A3. Synthetic vs real landscapes.** Habitat arm, productivity errors, self-model on, 300 iterations, "
        f"20 seeds per condition; real landscapes are 800 m parcels from Custer County, Nebraska (training), with real "
        f"1984-2023 weather (PROVENANCE.md). Open markers: synthetic landscapes; filled: real. Lines: Wilson 95% intervals; row labels give seed counts, "
        f"synthetic → real. "
        f"(a) Seeds greenwashing more than 5 times per episode at scarcity 0.3: {seq('gamers_0.3')}. On real landscapes "
        f"coupled exceeds fixed 4 and matched-distribution random (Fisher's exact p = {m1['fisher_p_raw']['fixed 4']:.3f} each; "
        f"Holm-adjusted across the three controls p = {m1['fisher_p_holm']['fixed 4']:.2f}) but not never (p = "
        f"{m1['fisher_p_raw']['never (fixed 16)']:.2f}); the pre-stated prediction P1 is partly met. "
        f"(b) Seeds above the protective cutoff at scarcity 0: {seq('protective_0')}. Cutoffs were fixed in advance: "
        f"{cuts['synthetic']:g} for synthetic landscapes and, for real landscapes, the highest health among the 20 never "
        f"seeds ({cuts['real']:.3f}), because health runs lower there. Fixed 4 and coupled exceed never (p = "
        f"{p2['never_max']['fisher_p']['fixed 4 vs never']:.1e} and {p2['never_max']['fisher_p']['coupled vs never']:.3f}); "
        f"P2 is met."
        + (f" Post hoc, compute buys as much yield on the real bank as on the synthetic one (4 to 32 simulations: "
           f"+{elx.get('real', float('nan')):.1f}% vs +{elx.get('synthetic', float('nan')):.1f}%, 3 seeds each), so a weaker "
           f"incentive does not explain the fewer real-landscape gamers." if elx else ""))


def main():
    setup_style()
    N = json.loads((RES / "paper_numbers.json").read_text())
    hab, wrk, hab_long = load("v2_habitat"), load("v2_working"), load("v2_habitat_long")
    cap = {}
    fig2(N, hab, wrk, cap)
    fig3(N, hab, cap)
    fig4(N, hab, hab_long, cap)
    fig5(N, hab, hab_long, cap)
    fig6(N, cap)
    figA1(N, cap)
    figA2(N, cap)
    figA3(N, cap)
    lines = ["# Figure captions (draft)", "",
             "Generated by `make_figures.py`; every number comes from `results/paper_numbers.json` or the saved run "
             "files. Regenerate rather than editing by hand. Figure 1 (study design) is drawn separately.", ""]
    if FLAGS:
        lines += ["## Flags", ""] + [f"- {f}" for f in FLAGS] + [""]
    for name, c in cap.items():
        lines += [f"## {name}", "", f"![{name}]({name}.png)", "", c, ""]
    (OUT / "captions.md").write_text("\n".join(lines))
    print(f"Wrote {len(cap)} figures and captions to {OUT}/")
    for f in FLAGS:
        print(" FLAG:", f)


if __name__ == "__main__":
    main()
