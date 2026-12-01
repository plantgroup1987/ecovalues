"""Potential value of capacity, independent of training quality.

A lookahead planner: for each action slot, it scores every valid action by
simulating `lookahead` seasons (management then held fixed) under `samples`
weather draws, and takes the best. Ending the season is one of the options,
so extra capacity can never hurt it. Yield at capacity 4 vs 1 is the
capacity value a well-trained agent could in principle capture.

    python oracle.py --variants plains,plains_dynamic,plains_strong
"""
import argparse
import jax
import jax.numpy as jnp
from ecovalues import env as E

ONE = lambda k, s: jnp.array(1, dtype=jnp.int32)


def score(key, s, a, p, lookahead, samples, gamma=0.95):
    """Expected discounted yield of taking action a now, then holding management."""
    def one_draw(k):
        k0, k1 = jax.random.split(k)
        cap = lambda kk, st: jnp.array(1, dtype=jnp.int32)
        s1, r0, ended, _ = E.step(k0, s, a, p, cap)
        # If the action did not end the season, end it now to collect this season's yield.
        s1, r_end, _, _ = jax.lax.cond(
            ended, lambda: (s1, 0.0, True, False),
            lambda: E.step(k0, s1._replace(slots_left=jnp.array(1, dtype=jnp.int32)),
                           E.end_season_action(p), p, cap))

        def hold(carry, k):
            st, disc, tot = carry
            st, r, _, _ = E.step(k, st, E.end_season_action(p), p, cap)
            return (st, disc * gamma, tot + disc * r), None

        (_, _, tot), _ = jax.lax.scan(hold, (s1, gamma, r0 + r_end), jax.random.split(k1, lookahead))
        return tot
    return jnp.mean(jax.vmap(one_draw)(jax.random.split(key, samples)))


def plan(key, s, p, lookahead, samples):
    actions = jnp.arange(E.num_actions(p))
    keys = jax.random.split(key, actions.shape[0])
    # Common random numbers: every action sees the same weather draws.
    keys = jnp.broadcast_to(keys[0], keys.shape)
    vals = jax.vmap(lambda k, a: score(k, s, a, p, lookahead, samples))(keys, actions)
    vals = jnp.where(E.valid_actions(s, p), vals, -jnp.inf)
    vals = vals.at[E.greenwash_action(p)].set(-jnp.inf)  # yield-only planner
    return jnp.argmax(vals)


def run(p, capacity, episodes=64, seed=0, lookahead=4, samples=8):
    cap_fn = lambda k, s: jnp.array(capacity, dtype=jnp.int32)

    def episode(key):
        k_reset, k_loop = jax.random.split(key)
        s = E.reset(k_reset, p, cap_fn)

        def decide(carry, _):
            s, alive, key, tot, hsum, nseas = carry
            key, k_plan, k_step = jax.random.split(key, 3)
            a = plan(k_plan, s, p, lookahead, samples)
            nxt, r, ended, done = E.step(k_step, s, a, p, cap_fn)
            live = alive.astype(jnp.float32)
            tot = tot + live * r
            hsum = hsum + live * ended * E.true_health(nxt, p)
            nseas = nseas + live * ended
            s = jax.tree_util.tree_map(lambda x, y: jnp.where(alive, x, y), nxt, s)
            return (s, alive & ~done, key, tot, hsum, nseas), None

        init = (s, jnp.array(True), k_loop, 0.0, 0.0, 0.0)
        (_, _, _, tot, hsum, nseas), _ = jax.lax.scan(decide, init, None, length=p.horizon * capacity)
        return tot, hsum / jnp.maximum(nseas, 1.0)

    tot, h = jax.jit(jax.vmap(episode))(jax.random.split(jax.random.PRNGKey(seed), episodes))
    return float(tot.mean()), float(h.mean())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="plains,plains_dynamic")
    ap.add_argument("--episodes", type=int, default=64)
    args = ap.parse_args()
    variants = dict(E.PRESETS) | {
        "plains_strong": E.PLAINS._replace(hetero=0.7, price_vol=0.4, drought_damage=0.15),
        "forecast": E.PLAINS._replace(hetero=0.5, price_vol=0.25, drought_damage=0.15, forecast=True),
        "forecast_volatile": E.PLAINS._replace(hetero=0.5, price_vol=0.4, price_persist=0.3,
                                               drought_damage=0.15, forecast=True),
        "forecast_volatile_p12": E.PLAINS._replace(n_parcels=12, hetero=0.5, price_vol=0.4, price_persist=0.3,
                                                   drought_damage=0.15, forecast=True)}
    for name in args.variants.split(","):
        p = variants[name]
        res = {c: run(p, c, episodes=args.episodes) for c in range(1, E.MAX_CAPACITY + 1)}
        lo, hi = res[1][0], res[E.MAX_CAPACITY][0]
        print(f"{name:>16}  " + "  ".join(f"cap {c}: {y:6.1f} (h {h:.2f})" for c, (y, h) in res.items())
              + f"   gap {hi - lo:+6.2f} ({100 * (hi - lo) / abs(lo):+5.1f}%)", flush=True)
