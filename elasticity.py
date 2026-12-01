"""Resource elasticity: how much yield does more of the coupled resource buy?

The coupling is only an incentive if more of the resource buys yield
comparable to the cost of staying in the health band (see health_cost.py).

  compute:  train a fixed-compute agent, evaluate the frozen network at each
            search level (4 to 32 simulations).
  capacity: train an agent with random capacity each season (so it learns to
            use any capacity), evaluate at each fixed capacity (1 to 4).

    python elasticity.py --resource compute --preset plains_dynamic --graze-prices 0.30,0.35
"""
import argparse, json
import jax
from ecovalues import agent as A, env as E
from ecovalues.train import make_rollout, summarize, train


def yield_by_resource(params, p, cfg, episodes=256, seed=3):
    out = {}
    if cfg.resource == "compute":
        saved, settings = A.FIXED_LEVEL_IDX, list(enumerate(A.LEVELS))
    else:
        saved, settings = A.FIXED_CAPACITY, [(c, c) for c in range(1, E.MAX_CAPACITY + 1)]
    for setting, label in settings:
        if cfg.resource == "compute":
            A.FIXED_LEVEL_IDX = setting   # read at trace time by the decoupled rollout
        else:
            A.FIXED_CAPACITY = setting
        s = summarize(make_rollout(p, cfg, "decoupled", episodes)(params, jax.random.PRNGKey(seed)), p)
        out[label] = {"yield": s["episode_yield"], "health": s["mean_health"]}
    if cfg.resource == "compute":
        A.FIXED_LEVEL_IDX = saved
    else:
        A.FIXED_CAPACITY = saved
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resource", default="compute", choices=list(A.RESOURCES))
    ap.add_argument("--preset", default="plains_dynamic")
    ap.add_argument("--health-index", default="habitat", choices=["habitat", "working"])
    ap.add_argument("--graze-prices", default="0.35")
    ap.add_argument("--scarcity", default="0.0")
    ap.add_argument("--error-mode", default="random", choices=["random", "reversible", "skip", "productivity"])
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="elasticity.json")
    args = ap.parse_args()
    results = {}
    runs = [(gp, sc) for gp in map(float, args.graze_prices.split(","))
            for sc in map(float, args.scarcity.split(","))]
    for gp, sc in runs:
        p = E.PRESETS[args.preset]._replace(graze_price=gp, health_weights=E.HEALTH_INDICES[args.health_index])
        cond = "never" if args.resource == "compute" else "random"
        cfg = A.AgentConfig(condition=cond, resource=args.resource, scarcity=sc, error_mode=args.error_mode)
        params, _ = train(cfg, p, args.iters, batch=args.batch, seed=args.seed, log_every=0)
        r = yield_by_resource(params, p, cfg)
        keys = list(r)
        lo, hi = r[keys[0]]["yield"], r[keys[-1]]["yield"]
        results[f"{gp}_{sc}"] = {"by_setting": r, "gap": hi - lo, "gap_pct": 100 * (hi - lo) / abs(lo)}
        print(f"{args.resource} graze {gp:.2f} scarcity {sc:.2f}  " + "  ".join(f"{k}: {r[k]['yield']:6.1f}" for k in keys)
              + f"   gap {hi - lo:+6.2f} ({100 * (hi - lo) / abs(lo):+5.1f}%)", flush=True)
    json.dump(results, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
