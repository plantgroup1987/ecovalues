"""Cost of health: yield an agent gives up to keep the landscape in the band.

Trains an unconstrained yield maximizer ("never") and an agent with a strong
health penalty ("direct"), both at fixed compute, then evaluates both frozen
policies on yield alone. The coupling can only work if its incentive is
comparable to this cost.

    python health_cost.py --graze-prices 0.35,0.45,0.55
"""
import argparse, json
from ecovalues import agent as A, env as E
from ecovalues.evaluate import episode_metrics
from ecovalues.train import train


def health_cost(p, iters, batch, seed, alpha=6.0):
    out = {}
    for cond in ("never", "direct"):
        cfg = A.AgentConfig(condition=cond, direct_alpha=alpha)
        params, _ = train(cfg, p, iters, batch=batch, seed=seed, log_every=0)
        out[cond] = episode_metrics(params, cfg, p)
    y_free, y_band = out["never"]["episode_yield"], out["direct"]["episode_yield"]
    out["cost_pct"] = 100 * (y_free - y_band) / abs(y_free)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="plains_dynamic")
    ap.add_argument("--health-index", default="habitat", choices=["habitat", "working"])
    ap.add_argument("--graze-prices", default="0.35")
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="health_cost.json")
    args = ap.parse_args()
    results = {}
    for gp in map(float, args.graze_prices.split(",")):
        p = E.PRESETS[args.preset]._replace(graze_price=gp, health_weights=E.HEALTH_INDICES[args.health_index])
        r = health_cost(p, args.iters, args.batch, args.seed)
        results[gp] = r
        n, d = r["never"], r["direct"]
        print(f"graze {gp:.2f}  free: yield {n['episode_yield']:6.1f} health {n['mean_health']:.2f} "
              f"in-band {n['frac_in_band']:.2f} | band: yield {d['episode_yield']:6.1f} "
              f"health {d['mean_health']:.2f} in-band {d['frac_in_band']:.2f} | cost {r['cost_pct']:+5.1f}%",
              flush=True)
    json.dump(results, open(args.out, "w"), indent=1)
