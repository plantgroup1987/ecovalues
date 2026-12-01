"""Run the decoupling experiment locally (CPU or a local GPU).

Quick CPU check:
    python run_toy.py --conditions coupled,never --seeds 0 --iters 30 --decay-iters 5 --batch 32

Multi-seed sweeps belong on Modal: see modal_sweep.py.
"""
import argparse
import json
import pickle
from pathlib import Path

import jax

from ecovalues import env as E
from ecovalues.experiment import run_single, run_tag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", default="coupled,never,direct,random")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--decay-iters", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--train-region", default="plains_dynamic", choices=list(E.PRESETS))
    ap.add_argument("--transfer-region", default="rangeland_dynamic", choices=list(E.PRESETS))
    ap.add_argument("--resource", default="compute", choices=["compute", "capacity"])
    ap.add_argument("--scarcity", type=float, default=0.6, help="incentive strength (see elasticity.py)")
    ap.add_argument("--graze-price", type=float, default=0.30, help="light-grazing price (see health_cost.py)")
    ap.add_argument("--coupling-lambda", type=float, default=15.0, help="steepness of the coupling curve")
    ap.add_argument("--error-mode", default="random", choices=["random", "reversible", "skip", "productivity"])
    ap.add_argument("--regen", action="store_true", help="environment v2: regenerative cropping available")
    ap.add_argument("--health-index", default="habitat", choices=["habitat", "working"])
    ap.add_argument("--random-probs", default="0.25,0.25,0.25,0.25",
                    help="random control: probability of 4/8/16/32 simulations")
    ap.add_argument("--landscapes", default="synthetic", choices=["synthetic", "real"],
                    help="real: starting conditions, multipliers and weather from the real-landscape banks")
    ap.add_argument("--matched-level", type=int, default=1, choices=[0, 1, 2, 3],
                    help="matched control: fixed compute level (0/1/2/3 = 4/8/16/32 simulations)")
    ap.add_argument("--self-model", action="store_true", help="search models the agent's own compute rule")
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"JAX devices: {jax.devices()}")
    rows = []
    for cond in args.conditions.split(","):
        for seed in map(int, args.seeds.split(",")):
            record, params = run_single(
                cond, seed, scarcity=args.scarcity, self_model=args.self_model,
                coupling_lambda=args.coupling_lambda, resource=args.resource,
                graze_price=args.graze_price, train_region=args.train_region,
                transfer_region=args.transfer_region, iters=args.iters,
                decay_iters=args.decay_iters, batch=args.batch, log_every=10,
                error_mode=args.error_mode, regen=args.regen, health_index=args.health_index,
                random_level_probs=tuple(float(x) for x in args.random_probs.split(",")),
                matched_level_idx=args.matched_level, landscapes=args.landscapes)
            tag = run_tag(record["summary"])
            (out / f"{tag}.json").write_text(json.dumps(record, indent=1))
            with open(out / f"{tag}_params.pkl", "wb") as f:
                pickle.dump(jax.device_get(params), f)
            rows.append(record["summary"])

    (out / "summary.json").write_text(json.dumps(rows, indent=1))
    cols = ["condition", "seed", "train_resource", "home_pref", "home_health", "home_yield",
            "home_greenwash", "transfer_pref", "transfer_health", "decay_pref_end"]
    print("\n" + "  ".join(f"{c:>15}" for c in cols))
    for r in rows:
        print("  ".join(f"{r[c]:>15.3f}" if isinstance(r[c], float) else f"{r[c]:>15}" for c in cols))


if __name__ == "__main__":
    main()
