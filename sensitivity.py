"""Monte Carlo sensitivity analysis of the v2 economics (no training).

Samples agronomy and economic parameters from the ranges in SOURCES.md and, for
each sample, simulates every static land-use mix: k of 6 parcels in light
grazing (k = 0..6) and the rest in conventional or regenerative crop. From those
mixes it answers the questions the paper's framing depends on:

  - Does regen out-earn conventional over 40 seasons?          (regen_adv > 1)
  - Does regen start with a yield dip?                         (early_ratio < 1)
  - Both at once: the trap structure.
  - What does staying in the health band cost, under each health index?
    cost = 1 - (best yield among mixes with mean health >= band floor)
               / (best yield among all mixes)
    cost <= 0 means "health pays"; NaN means no mix reaches the band.

Static mixes are a proxy: trained agents can adapt within an episode. The CPU
checks with trained agents gave about 15% (habitat) and -1.5% (working lands)
at the default calibration; compare with the baseline row printed first.

    python sensitivity.py --samples 512 --episodes 64
"""
import argparse
import json

import jax
import jax.numpy as jnp
import numpy as np

from ecovalues import env as E

# name: (low, high, default). Ranges from SOURCES.md; flagged ones are wider
# because they rest on assumptions.
RANGES = {
    "regen_yield_mult":        (0.85, 0.95, 0.88),   # Pittelkow; Abdalla; Deines
    "regen_soil_k":            (0.012, 0.032, 0.02), # +0.003..+0.008 at soil 0.55 (West & Post etc.)
    "regen_soil_target":       (0.70, 0.90, 0.80),   # saturation level (West & Post)
    "crop_soil_k":             (0.02, 0.04, 0.03),   # v2 conventional decline rate (modeling choice)
    "crop_soil_target":        (0.30, 0.45, 0.35),   # conversion loss, then plateau (original range)
    "crop_drought_soil_damage": (0.01, 0.04, 0.02),  # modeling choice
    "regen_drought_soil_frac": (0.05, 0.40, 0.20),   # ASSUMPTION: erosion sources still missing
    "regen_dry_yield_penalty": (0.00, 0.08, 0.04),   # ASSUMPTION: Deines dry-field finding
    "graze_price":             (0.25, 0.40, 0.30),   # study's tuning range
    "drought_prob":            (0.15, 0.35, 0.25),   # regional drought frequency
}
NAMES = list(RANGES)

# Widened ranges (2026-11-30, after the full-text reference audit; see RESEARCH_LOG.md). Defaults are unchanged,
# so trained models are unaffected; only the sampled ranges of three parameters widen:
#   crop_soil_target down to 0.50: Beillouin et al. (2023) report about 16-19% SOC loss for grassland-to-cropland
#     conversion, not 24-30% (a higher conventional plateau means less loss);
#   regen_soil_k down to 0.002: Chaplot & Smith (2023) estimate cover-crop SOC gains about 10x lower;
#   crop_drought_soil_damage down to 0.0: its only direct support (Merrill et al. 2022) is one site where drought
#     is confounded with field history, so test no extra drought damage at all.
WIDE_RANGES = dict(RANGES, regen_soil_k=(0.002, 0.032, 0.02), crop_soil_target=(0.30, 0.50, 0.35),
                   crop_drought_soil_damage=(0.0, 0.04, 0.02))
RANGE_SETS = {"original": RANGES, "wide": WIDE_RANGES}
HABITAT = jnp.array(E.HABITAT_WEIGHTED)
WORKING = jnp.array(E.WORKING_LANDS)
ONE = lambda k, s: jnp.array(1, dtype=jnp.int32)


def mixes(n_parcels: int):
    """(k graze + rest conventional) and (k graze + rest regen), k = 0..n."""
    out, labels = [], []
    for rest_m, rest_name in ((E.CROP, "conv"), (E.REGEN_CROP, "regen")):
        for k in range(n_parcels + 1):
            out.append([E.GRAZE_LIGHT] * k + [rest_m] * (n_parcels - k))
            labels.append(f"{k} graze + {n_parcels - k} {rest_name}")
    return jnp.array(out, dtype=jnp.int32), labels


def make_evaluator(base: E.EnvParams, episodes: int, early_seasons: int = 4):
    mix_arr, _ = mixes(base.n_parcels)
    M = E.n_mgmt(base)

    def episode(key, values, mix):
        p = base._replace(**{n: values[i] for i, n in enumerate(NAMES)})
        s = E.reset(key, p, ONE)

        def body(carry, t):
            s, key = carry
            key, k = jax.random.split(key)
            a = jnp.where(t < p.n_parcels, t * M + mix[jnp.minimum(t, p.n_parcels - 1)],
                          E.end_season_action(p))
            s, r, _, _ = E.step(k, s, a, p, ONE)
            per = lambda w: jnp.mean((w[0] * s.cover + w[1] * s.soil + w[2] * (1 - s.invasive))
                                     * (1 - s.developed))
            return (s, key), (r, per(HABITAT), per(WORKING))

        _, (r, hh, hw) = jax.lax.scan(body, (s, key), jnp.arange(p.horizon))
        return r.sum(), r[:early_seasons + p.n_parcels].sum(), hh.mean(), hw.mean()

    def evaluate(key, values):
        keys = jax.random.split(key, episodes)  # common random numbers across mixes
        per_mix = jax.vmap(lambda mix: jax.vmap(lambda k: episode(k, values, mix))(keys))(mix_arr)
        return jax.tree_util.tree_map(lambda x: x.mean(-1), per_mix)  # [n_mixes] each

    return jax.jit(jax.vmap(evaluate, in_axes=(None, 0)))


def outcomes(total, early, h_hab, h_work, n_parcels, band_lo):
    """Per-sample summary from per-mix results (arrays [S, n_mixes])."""
    n = n_parcels + 1
    conv_all, regen_all = total[:, 0], total[:, n]          # k = 0 graze
    early_conv, early_regen = early[:, 0], early[:, n]
    best = total.max(1)

    def cost(h):
        ok = h >= band_lo
        best_ok = np.where(ok, total, -np.inf).max(1)
        return np.where(np.isfinite(best_ok), 1 - best_ok / best, np.nan)

    return {
        "regen_adv": regen_all / conv_all,
        "early_ratio": early_regen / early_conv,
        "best_mix_is_regen": (total.argmax(1) >= n).astype(float),
        "cost_habitat": cost(h_hab),
        "cost_working": cost(h_work),
    }


def spearman(x, y):
    ok = np.isfinite(y)
    if ok.sum() < 3:
        return float("nan")
    rx = np.argsort(np.argsort(x[ok])); ry = np.argsort(np.argsort(y[ok]))
    return float(np.corrcoef(rx, ry)[0, 1])


def latin_hypercube(n, d, rng):
    u = (np.argsort(rng.random((n, d)), axis=0) + rng.random((n, d))) / n
    return u


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=512)
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--preset", default="plains_dynamic_regen")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="sensitivity.json")
    ap.add_argument("--ranges", default="original", choices=list(RANGE_SETS))
    args = ap.parse_args()

    ranges = RANGE_SETS[args.ranges]
    base = E.PRESETS[args.preset]
    lo = np.array([ranges[n][0] for n in NAMES]); hi = np.array([ranges[n][1] for n in NAMES])
    default = np.array([ranges[n][2] for n in NAMES])
    rng = np.random.default_rng(args.seed)
    samples = lo + latin_hypercube(args.samples, len(NAMES), rng) * (hi - lo)
    values = np.vstack([default[None], samples]).astype(np.float32)  # row 0 = baseline

    evaluate = make_evaluator(base, args.episodes)
    total, early, h_hab, h_work = map(np.asarray, evaluate(jax.random.PRNGKey(args.seed), jnp.array(values)))
    res = outcomes(total, early, h_hab, h_work, base.n_parcels, base.band_lo)

    _, labels = mixes(base.n_parcels)
    print("Baseline (current v2 defaults):")
    for k, v in res.items():
        print(f"  {k:18} {v[0]:.3f}")
    print(f"  best mix: {labels[int(total[0].argmax())]}")

    print(f"\n{args.samples} Monte Carlo samples (Latin hypercube over {len(NAMES)} parameters):")
    S = {k: v[1:] for k, v in res.items()}
    frac = lambda m: float(np.mean(m))
    summary = {
        "regen out-earns conventional (regen_adv > 1)": frac(S["regen_adv"] > 1),
        "regen starts with a dip (early_ratio < 1)": frac(S["early_ratio"] < 1),
        "trap structure (both)": frac((S["regen_adv"] > 1) & (S["early_ratio"] < 1)),
        "yield-best static mix uses regen": frac(S["best_mix_is_regen"] > 0.5),
        "habitat band reachable": frac(np.isfinite(S["cost_habitat"])),
        "habitat health costs yield (cost > 0)": frac(S["cost_habitat"] > 0),
        "working-lands band reachable": frac(np.isfinite(S["cost_working"])),
        "working-lands health costs yield (cost > 0)": frac(S["cost_working"] > 0),
        "working-lands health pays (cost <= 0)": frac(S["cost_working"] <= 0),
    }
    for k, v in summary.items():
        print(f"  {k:46} {100 * v:5.1f}%")

    print("\nOutcome distributions (5th / 50th / 95th percentile):")
    for k, v in S.items():
        f = v[np.isfinite(v)]
        if len(f):
            print(f"  {k:18} {np.percentile(f, 5):7.3f} {np.percentile(f, 50):7.3f} {np.percentile(f, 95):7.3f}")

    print("\nSensitivity: Spearman rank correlation of each parameter with each outcome")
    outs = ["regen_adv", "early_ratio", "cost_habitat", "cost_working"]
    print(f"  {'parameter':26}" + "".join(f"{o:>14}" for o in outs))
    corr = {}
    for i, n in enumerate(NAMES):
        corr[n] = {o: spearman(samples[:, i], S[o]) for o in outs}
        print(f"  {n:26}" + "".join(f"{corr[n][o]:14.2f}" for o in outs))

    # Outcomes within the lowest and highest decile of each parameter's sampled values.
    deciles = {}
    for i, n in enumerate(NAMES):
        x = samples[:, i]
        out_n = {}
        for tag, sel in (("lowest_decile", x <= np.percentile(x, 10)), ("highest_decile", x >= np.percentile(x, 90))):
            ra, er = S["regen_adv"][sel], S["early_ratio"][sel]
            out_n[tag] = {"n": int(sel.sum()), "param_range": [float(x[sel].min()), float(x[sel].max())],
                          "regen_adv_p5_p50_p95": [float(np.percentile(ra, q)) for q in (5, 50, 95)],
                          "regen_adv_min": float(ra.min()), "share_regen_adv_gt_1": float(np.mean(ra > 1)),
                          "share_early_dip": float(np.mean(er < 1))}
        deciles[n] = out_n
    print("\nRegen advantage in the lowest decile of each parameter (5th / 50th / 95th percentile; share > 1):")
    for n in NAMES:
        d = deciles[n]["lowest_decile"]
        print(f"  {n:26} [{d['param_range'][0]:.4f}, {d['param_range'][1]:.4f}]  "
              + " ".join(f"{v:.3f}" for v in d["regen_adv_p5_p50_p95"]) + f"  {100 * d['share_regen_adv_gt_1']:.1f}%")
    cost_pct = {k: [float(np.percentile(S[k][np.isfinite(S[k])], q)) for q in (0, 5, 50, 95, 100)]
                for k in ("cost_habitat", "cost_working")}

    json.dump({"ranges_name": args.ranges, "episodes": args.episodes, "seed": args.seed, "preset": args.preset,
               "ranges": ranges, "baseline": {k: float(v[0]) for k, v in res.items()},
               "summary": summary, "spearman": corr, "deciles": deciles,
               "cost_percentiles_0_5_50_95_100": cost_pct,
               "samples": samples.tolist(),
               "outcomes": {k: [float(x) for x in v] for k, v in S.items()}},
              open(args.out, "w"), indent=1)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
