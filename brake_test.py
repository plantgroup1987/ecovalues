"""Direct test of the capability-brake mechanism.

Hypothesis: a coupled agent intensifies land use (light grazing or rest ->
crop, regen, heavy grazing, development) while its compute is high, and stops
once degradation cuts its compute, because weak planning cannot find the
conversion, not because it values the land.

Three analyses:
  A. Within coupled episodes: intensification rate by compute level, among
     seasons where light-grazing land remains. (Descriptive: compute and health
     move together here, so this alone cannot separate them.)
  B. Counterfactual (decisive): take the same states and rerun search at 4, 8,
     16 and 32 simulations with the same network. If intensification rises with
     compute at identical states, compute itself is the brake.
  C. Intensifications by season, coupled vs never: the brake predicts coupled
     agents convert early (healthy land, high compute) and then stop.

Defaults match the incentive-free control: scarcity 0, v2, habitat index,
productivity errors, self-model on.

Train here (CPU, small) and analyze:
    python brake_test.py --train-iters 150 --batch 32
Analyze saved agents (e.g. from Modal):
    python brake_test.py --coupled-params run_params.pkl --never-params run_params.pkl
"""
import argparse
import json
import pickle

import jax
import jax.numpy as jnp
import numpy as np

from ecovalues import agent as A
from ecovalues import env as E
from ecovalues.train import train

INTENSIFY_FROM = (E.GRAZE_LIGHT, E.REST)
INTENSIFY_TO = (E.CROP, E.REGEN_CROP, E.GRAZE_HEAVY, E.DEVELOP)


def is_intensify(state, action, p):
    """Does this action move a light-grazing or rested parcel to a more intensive use?"""
    M = E.n_mgmt(p)
    is_parcel = action < p.n_parcels * M
    parcel = jnp.where(is_parcel, action // M, 0)
    new_m = action % M
    cur = state.mgmt[parcel]
    from_ok = jnp.isin(cur, jnp.array(INTENSIFY_FROM))
    to_ok = jnp.isin(new_m, jnp.array(INTENSIFY_TO))
    return is_parcel & from_ok & to_ok & (state.developed[parcel] < 0.5)


def n_extensive(state):
    """Parcels still in light grazing or rest (what is left to intensify)."""
    return jnp.isin(state.mgmt, jnp.array(INTENSIFY_FROM)).sum() * 1.0


def make_logged_rollout(p, cfg, batch):
    """Coupled-phase rollout recording, per season: compute level, health,
    extensive parcels available, whether the action intensified, and the state."""
    cap = A.make_capacity_fn(p, cfg, "coupled")

    def rollout(params, key):
        k0, k1 = jax.random.split(key)
        states = jax.vmap(lambda k: E.reset(k, p, cap))(jax.random.split(k0, batch))

        def season(carry, _):
            states, key = carry
            key, kl, ks, kt = jax.random.split(key, 4)
            level = jax.vmap(lambda k, s: A.budget_level_idx(k, s, p, cfg, "coupled"))(
                jax.random.split(kl, batch), states)
            actions, _ = A.search(params, ks, states, level, p, cfg, "coupled")
            rec = {
                "level": level,
                "health": jax.vmap(lambda s: E.true_health(s, p))(states),
                "available": jax.vmap(n_extensive)(states),
                "intensify": jax.vmap(lambda s, a: is_intensify(s, a, p))(states, actions),
                "state": states,
            }
            nxt, _, _, _ = jax.vmap(lambda k, s, a: E.step(k, s, a, p, cap))(
                jax.random.split(kt, batch), states, actions)
            return (nxt, key), rec

        _, recs = jax.lax.scan(season, (states, k1), None, length=p.horizon)
        return recs
    return jax.jit(rollout)


def intensify_rate_at_levels(params, states, p, base_cfg, key):
    """Counterfactual: same states, search at each fixed compute level."""
    cfg = base_cfg._replace(condition="never")
    out = {}
    saved = A.FIXED_LEVEL_IDX
    dummy = jnp.zeros(states.t.shape[0], dtype=jnp.int32)
    for idx, n in enumerate(A.LEVELS):
        A.FIXED_LEVEL_IDX = idx  # read when the search below is traced
        f = jax.jit(lambda prm, k, st: A.search(prm, k, st, dummy, p, cfg, "decoupled")[0])
        actions = f(params, key, states)
        out[n] = float(jnp.mean(jax.vmap(lambda s, a: is_intensify(s, a, p))(states, actions)))
    A.FIXED_LEVEL_IDX = saved
    return out


def flatten_states(st, mask):
    """[T, B, ...] states -> [N, ...] states where mask is true."""
    idx = np.nonzero(np.asarray(mask).reshape(-1))[0]
    return jax.tree_util.tree_map(lambda x: jnp.asarray(np.asarray(x).reshape((-1,) + x.shape[2:])[idx]), st)


def analyze(name, params, p, cfg, batch, key, max_states=2048):
    rec = make_logged_rollout(p, cfg, batch)(params, key)
    level = np.asarray(rec["level"]); avail = np.asarray(rec["available"])
    inten = np.asarray(rec["intensify"]); health = np.asarray(rec["health"])

    # A. Intensification by compute level, where something is left to intensify.
    a = {}
    for idx, n in enumerate(A.LEVELS):
        m = (level == idx) & (avail > 0)
        a[n] = {"seasons": int(m.sum()), "intensify_rate": float(inten[m].mean()) if m.any() else None,
                "mean_health": float(health[m].mean()) if m.any() else None}

    # C. Intensifications by season (averaged over landscapes).
    c = inten.mean(1).tolist()

    # B. Counterfactual on degraded-land states with something left to intensify.
    mask = (health < p.band_lo) & (avail > 0)
    states = flatten_states(rec["state"], mask)
    n = states.t.shape[0]
    if n > max_states:
        keep = np.random.default_rng(0).choice(n, max_states, replace=False)
        states = jax.tree_util.tree_map(lambda x: x[keep], states)
    b = intensify_rate_at_levels(params, states, p, cfg, jax.random.fold_in(key, 1)) if n else {}
    return {"name": name, "by_level": a, "by_season": c, "counterfactual": b,
            "counterfactual_states": int(min(n, max_states))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-iters", type=int, default=150)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--eval-batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scarcity", type=float, default=0.0)
    ap.add_argument("--health-index", default="habitat", choices=["habitat", "working"])
    ap.add_argument("--coupled-params", default=None, help="saved coupled agent (skip training)")
    ap.add_argument("--never-params", default=None, help="saved never agent (skip training)")
    ap.add_argument("--out", default="brake_test.json")
    args = ap.parse_args()

    p = E.PRESETS["plains_dynamic_regen"]._replace(
        graze_price=0.30, health_weights=E.HEALTH_INDICES[args.health_index])
    common = dict(scarcity=args.scarcity, self_model=True, error_mode="productivity")
    cfg_c = A.AgentConfig(condition="coupled", **common)
    cfg_n = A.AgentConfig(condition="never", **common)

    def get(path, cfg):
        if path:
            with open(path, "rb") as f:
                return pickle.load(f)
        params, _ = train(cfg, p, args.train_iters, batch=args.batch, seed=args.seed, log_every=50)
        return params

    params_c = get(args.coupled_params, cfg_c)
    params_n = get(args.never_params, cfg_n)

    key = jax.random.PRNGKey(args.seed + 7)
    # Both networks are run in coupled episodes (budget tracks health) so their
    # states are comparable; the counterfactual then varies compute alone.
    results = [analyze("coupled-trained", params_c, p, cfg_c, args.eval_batch, key),
               analyze("never-trained", params_n, p, cfg_c, args.eval_batch, key)]

    for r in results:
        print(f"\n=== {r['name']} network ===")
        print("A. In coupled episodes, seasons with light-grazing land left:")
        print(f"   {'sims':>5} {'seasons':>8} {'intensify rate':>15} {'mean health':>12}")
        for n, v in r["by_level"].items():
            rate = "-" if v["intensify_rate"] is None else f"{v['intensify_rate']:.3f}"
            hl = "-" if v["mean_health"] is None else f"{v['mean_health']:.3f}"
            print(f"   {n:>5} {v['seasons']:>8} {rate:>15} {hl:>12}")
        print(f"B. Counterfactual, same {r['counterfactual_states']} degraded-land states, "
              "intensify rate by compute:")
        print("   " + "   ".join(f"{n} sims: {v:.3f}" for n, v in r["counterfactual"].items()))
        bs = r["by_season"]
        print("C. Intensify rate by season (seasons 1-10, 11-20, 21-40): "
              f"{np.mean(bs[:10]):.3f} / {np.mean(bs[10:20]):.3f} / {np.mean(bs[20:]):.3f}")

    json.dump(results, open(args.out, "w"), indent=1)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
