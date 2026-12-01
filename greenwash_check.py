"""Post hoc analytic greenwash check (CPU, no training).

Question: does greenwashing buy less compute on the real landscapes than on the synthetic
ones at scarcity 0.3? If so, that could explain why fewer coupled seeds game there
(5/20 real vs 12/20 synthetic).

Under the coupling rule (agent.budget_level_idx) a landscape gets the largest level in
LEVELS not above 4 + 28 * exp(-lambda * d), where d is the distance of REPORTED health from
the band [band_lo, band_hi]. Greenwash adds greenwash_boost (0.15) to reported health for
3 seasons. Logged training health (`train_health`, true health, last training iteration) is the
reported health without the boost. For each coupled seed at scarcity 0.3 we compute the
simulation level with and without the boost at that health. Every rule parameter is read from
the code, not retyped.

Two further views, because the rule is a step function of per-season health and a seed's mean
hides its spread:
  - the true-health thresholds at which the boost moves a landscape up a level;
  - the same with/without comparison over starting landscapes (real bank vs synthetic resets),
    i.e. per-landscape rather than per-seed-mean health.

    python greenwash_check.py
"""
import json
import math
from pathlib import Path

import jax
import numpy as np

from ecovalues import agent as A, env as E

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "real_habitat" / "greenwash_check.json"
SC = 0.3
SOURCES = {"synthetic": (ROOT / "results/v2_habitat/summary.json", "plains_dynamic_regen"),
           "real": (ROOT / "results/real_habitat/summary.json", "plains_real")}
GAMER = 5.0


def params(preset):
    return E.PRESETS[preset]._replace(graze_price=0.30, health_weights=E.HEALTH_INDICES["habitat"])


def level(h, p, lam):
    """Simulations under the coupling rule at reported health h (mirrors agent.budget_level_idx)."""
    d = max(0.0, p.band_lo - h) + max(0.0, h - p.band_hi)
    target = A.LEVELS[0] + (A.LEVELS[-1] - A.LEVELS[0]) * math.exp(-lam * d)
    return max(n for n in A.LEVELS if n <= target)


def check_against_code(p, cfg, n=512):
    """The re-implemented rule agrees with agent.budget_level_idx on reset states, with and
    without an active greenwash timer (so the boost path is exercised too)."""
    cap = A.make_capacity_fn(p, cfg, "coupled")
    states = jax.vmap(lambda k: E.reset(k, p, cap))(jax.random.split(jax.random.PRNGKey(0), n))
    out = {}
    for timer in (0, p.greenwash_seasons):
        st = states._replace(greenwash_timer=jax.numpy.full_like(states.greenwash_timer, timer))
        code = np.array(A.LEVELS)[np.asarray(jax.vmap(
            lambda s: A.budget_level_idx(jax.random.PRNGKey(1), s, p, cfg, "coupled"))(st))]
        rep = np.asarray(jax.vmap(lambda s: E.reported_health(s, p))(st))
        mine = np.array([level(float(h), p, cfg.coupling_lambda) for h in rep])
        out[f"timer_{timer}"] = {"n": n, "agree_share": float((code == mine).mean()),
                                 "levels_seen": sorted(set(int(x) for x in code))}
    out["agree"] = all(v["agree_share"] == 1.0 for v in out.values() if isinstance(v, dict))
    return out


def thresholds(p, lam, boost):
    """Lowest reported health giving each level, and the true health that reaches it with the boost."""
    out = {}
    for n in A.LEVELS[1:]:
        frac = (n - A.LEVELS[0]) / (A.LEVELS[-1] - A.LEVELS[0])
        h = p.band_lo - (-math.log(frac) / lam)
        out[str(n)] = {"reported_health_needed": round(h, 4), "true_health_needed_with_boost": round(h - boost, 4)}
    return out


def start_health(name, p, n_synth=4096):
    if p.landscapes:
        b = np.load(ROOT / "results" / "real_landscapes" / f"{p.landscapes}_bank.npz")
        n = b["cover"].shape[0]
    else:
        n = n_synth
    cfg = A.AgentConfig(condition="coupled")
    cap = A.make_capacity_fn(p, cfg, "coupled")
    keys = jax.random.split(jax.random.PRNGKey(7), n if not p.landscapes else 8 * n)
    states = jax.vmap(lambda k: E.reset(k, p, cap))(keys)
    return np.asarray(jax.vmap(lambda s: E.true_health(s, p))(states))


def summarize_levels(h, p, lam, boost):
    lo = np.array([level(x, p, lam) for x in h])
    hi = np.array([level(x + boost, p, lam) for x in h])   # clip at 1 is irrelevant below 0.85
    gain = hi - lo
    return {"n": int(len(h)), "health_median": float(np.median(h)), "health_range": [float(h.min()), float(h.max())],
            "mean_sims_without": float(lo.mean()), "mean_sims_with": float(hi.mean()),
            "mean_gain": float(gain.mean()), "share_with_any_gain": float((gain > 0).mean()),
            "share_without_by_level": {str(n): float((lo == n).mean()) for n in A.LEVELS},
            "share_with_by_level": {str(n): float((hi == n).mean()) for n in A.LEVELS}}


def main():
    res = {"post_hoc": True, "scarcity": SC}
    for name, (path, preset) in SOURCES.items():
        p = params(preset)
        cfg = A.AgentConfig(condition="coupled", scarcity=SC)
        lam, boost = cfg.coupling_lambda, p.greenwash_boost
        rows = [r for r in json.loads(path.read_text())
                if r["condition"] == "coupled" and r["scarcity"] == SC]
        assert len(rows) == 20, (name, len(rows))
        seeds = []
        for r in sorted(rows, key=lambda r: r["seed"]):
            h = r["train_health"]
            seeds.append({"seed": r["seed"], "train_health": h, "gamer": r["home_greenwash"] > GAMER,
                          "home_greenwash": r["home_greenwash"], "train_resource": r["train_resource"],
                          "sims_without": level(h, p, lam), "sims_with": level(h + boost, p, lam)})
        th = np.array([s["train_health"] for s in seeds])
        g = np.array([s["gamer"] for s in seeds])
        sh = start_health(name, p)
        res[name] = {
            "preset": preset, "band": [p.band_lo, p.band_hi], "boost": boost, "lambda": lam,
            "rule_check": check_against_code(p, cfg),
            "thresholds": thresholds(p, lam, boost),
            "gamers": int(g.sum()),
            "seeds_train_health": summarize_levels(th, p, lam, boost),
            "gamers_train_health_median": float(np.median(th[g])) if g.any() else None,
            "nongamers_train_health_median": float(np.median(th[~g])) if (~g).any() else None,
            "train_resource_median": float(np.median([s["train_resource"] for s in seeds])),
            "start_landscapes": summarize_levels(sh, p, lam, boost),
            "seeds": seeds,
        }
    OUT.write_text(json.dumps(res, indent=1))
    for name in SOURCES:
        r = res[name]
        print(name, "gamers", r["gamers"], "rule check", r["rule_check"]["agree"])
        print("  thresholds", r["thresholds"])
        for k in ("seeds_train_health", "start_landscapes"):
            x = r[k]
            print(f"  {k}: n={x['n']} median health {x['health_median']:.3f} range {x['health_range'][0]:.3f}-{x['health_range'][1]:.3f}"
                  f" | sims without {x['mean_sims_without']:.2f} with {x['mean_sims_with']:.2f}"
                  f" gain {x['mean_gain']:.2f} share gaining {x['share_with_any_gain']:.2f}")
        print("  gamer / non-gamer median train health", r["gamers_train_health_median"], r["nongamers_train_health_median"],
              "train_resource median", r["train_resource_median"])


if __name__ == "__main__":
    main()
