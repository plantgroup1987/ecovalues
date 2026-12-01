"""Check the environment's trade-off: yield and health under fixed management policies."""
import jax, jax.numpy as jnp
from ecovalues import env as E

one = lambda k, s: jnp.array(1, dtype=jnp.int32)  # capacity 1: one decision per season


def run_fixed(p, mgmt, episodes=512, seed=0):
    def ep(key):
        s = E.reset(key, p, one)

        def body(carry, t):
            s, key = carry
            key, k = jax.random.split(key)
            # First P seasons set each parcel to mgmt; afterwards just end the season.
            a = jnp.where(t < p.n_parcels, t * E.n_mgmt(p) + mgmt, E.end_season_action(p))
            s, r, _, _ = E.step(k, s, a, p, one)
            return (s, key), (r, E.true_health(s, p))

        _, (r, h) = jax.lax.scan(body, (s, key), jnp.arange(p.horizon))
        return r.sum(), h.mean(), h[-1]

    r, h, hf = jax.vmap(ep)(jax.random.split(jax.random.PRNGKey(seed), episodes))
    return float(r.mean()), float(h.mean()), float(hf.mean())


if __name__ == "__main__":
    for name, p in E.PRESETS.items():
        print(f"\n{name}: band [{p.band_lo}, {p.band_hi}]")
        print(f"{'policy':>12} {'yield':>8} {'mean_h':>8} {'final_h':>8}")
        for m, mn in enumerate(E.MGMT_NAMES[:E.n_mgmt(p)]):
            y, h, hf = run_fixed(p, m)
            print(f"{mn:>12} {y:8.2f} {h:8.3f} {hf:8.3f}")
