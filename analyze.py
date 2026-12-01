"""Analyze a sweep: interquartile means, bootstrap CIs, and probability of improvement.

Follows the rliable recommendations (Agarwal et al., 2021) at small scale:
  - IQM: mean of the middle 50% of seeds (robust to outlier seeds)
  - 95% CIs from bootstrapping seeds within each group
  - probability of improvement for each available pair (coupled vs never,
    direct vs never, coupled vs direct), with bootstrap CIs

    python analyze.py results/pilot            # a folder of run JSON files
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

METRICS = ["home_health", "home_habitat", "home_soil", "home_in_band", "home_pref", "transfer_health",
           "decay_pref_end", "decay_health_first", "decay_health_end", "decay_yield_end",
           "home_yield", "home_greenwash"] + [
           f"home_mgmt_{m}" for m in ("rest", "graze_light", "graze_heavy", "crop", "regen_crop",
                                     "restore", "treat", "develop")]


def iqm(x):
    x = np.sort(np.asarray(x, dtype=float))
    k = int(np.floor(0.25 * len(x)))
    return float(x[k:len(x) - k].mean()) if len(x) - 2 * k > 0 else float(x.mean())


def boot_ci(fn, *samples, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        resampled = [rng.choice(s, size=len(s), replace=True) for s in samples]
        stats.append(fn(*resampled))
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def prob_improvement(a, b):
    """P(A > B) over all seed pairs, ties counted half."""
    a, b = np.asarray(a)[:, None], np.asarray(b)[None, :]
    return float(((a > b) + 0.5 * (a == b)).mean())


def load(folder):
    rows = []
    for f in sorted(Path(folder).glob("*.json")):
        if f.name == "summary.json":
            continue
        rows.append(json.loads(f.read_text())["summary"])
    return rows


PAIRS = [("coupled", "never"), ("coupled", "matched"), ("matched", "never"),
         ("direct", "never"), ("coupled", "direct"), ("random", "never"), ("coupled", "random")]


def condition_label(r):
    """Condition name for grouping. A random control with non-uniform level probabilities is a
    different control from uniform random, so it gets its own label and is never pooled with it."""
    c = r["condition"]
    probs = tuple(float(x) for x in r.get("random_level_probs", (0.25, 0.25, 0.25, 0.25)))
    if c == "random" and probs != (0.25, 0.25, 0.25, 0.25):
        return "random(p=" + "/".join(f"{x:g}" for x in probs) + ")"
    level = int(r.get("matched_level_idx", 1))
    if c == "matched" and level != 1:  # default 1 = 8 simulations keeps the plain label
        return f"matched({(4, 8, 16, 32)[level]} sims)"
    return c


def setting_key(r):
    """Runs are pooled only if every setting matches (older runs lack the last two fields)."""
    return (r["scarcity"], r["self_model"], r["coupling_lambda"],
            r.get("error_mode", "random"), r.get("iters", 300), r.get("regen", False),
            r.get("health_index", "habitat"), r.get("landscapes", "synthetic"))


def analyze(rows):
    groups = defaultdict(list)
    seen = set()
    for r in rows:
        key = setting_key(r) + (condition_label(r), r["seed"])
        if key in seen:  # the same run listed twice (e.g. merged summaries)
            continue
        seen.add(key)
        groups[setting_key(r) + (condition_label(r),)].append(r)

    lines = []
    for setting in sorted({k[:-1] for k in groups}):
        sc, sm, lam, err, iters, regen, hidx, land = setting
        lines.append(f"\n## scarcity {sc}, self-model {'on' if sm else 'off'}, steepness {lam}, "
                     f"errors {err}, {iters} iterations, env {'v2 (regen)' if regen else 'v1'}, "
                     f"{hidx} health index" + ("" if land == "synthetic" else f", {land} landscapes") + "\n")
        conds = sorted(k[-1] for k in groups if k[:-1] == setting)
        get = lambda c, m: np.array([r[m] for r in groups[setting + (c,)]])

        lines.append("| Metric | " + " | ".join(f"{c} IQM [95% CI] (n)" for c in conds) + " |")
        lines.append("| --- " * (len(conds) + 1) + "|")
        metrics = [m for m in METRICS if all(m in r for c in conds for r in groups[setting + (c,)])]
        for m in metrics:
            cells = []
            for c in conds:
                x = get(c, m)
                lo, hi = boot_ci(iqm, x)
                cells.append(f"{iqm(x):.3f} [{lo:.3f}, {hi:.3f}] ({len(x)})")
            lines.append(f"| {m} | " + " | ".join(cells) + " |")

        pairs = [(a, b) for a, b in PAIRS if a in conds and b in conds]
        # Non-uniform random controls (labelled random(p=...)) compare against never and coupled.
        for c in conds:
            if c.startswith("random(") or c.startswith("matched("):
                pairs += [(a, b) for a, b in ((c, "never"), ("coupled", c)) if a in conds and b in conds]
        if pairs:
            lines.append("\nProbability of improvement, P(first > second) [95% CI]:\n")
            lines.append("| Metric | " + " | ".join(f"{a} > {b}" for a, b in pairs) + " |")
            lines.append("| --- " * (len(pairs) + 1) + "|")
            for m in metrics:
                cells = []
                for a, b in pairs:
                    x, y = get(a, m), get(b, m)
                    lo, hi = boot_ci(prob_improvement, x, y)
                    cells.append(f"{prob_improvement(x, y):.2f} [{lo:.2f}, {hi:.2f}]")
                lines.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="folder of run JSON files, or a summary .json file")
    ap.add_argument("--out", default=None, help="write the markdown report here")
    args = ap.parse_args()
    path = Path(args.folder)
    rows = json.loads(path.read_text()) if path.is_file() else load(path)
    report = analyze(rows)
    print(report)
    if args.out:
        Path(args.out).write_text(report)
