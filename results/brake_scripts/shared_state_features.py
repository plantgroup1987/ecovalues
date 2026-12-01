import sys, pickle, glob, os
import jax, jax.numpy as jnp, numpy as np
sys.path.insert(0, os.getcwd())
import brake_test as BT
from ecovalues import agent as A, env as E
PDIR = sys.argv[1]
p = E.PRESETS["plains_dynamic_regen"]._replace(graze_price=0.30, health_weights=E.HEALTH_INDICES["habitat"])
cfg_c = A.AgentConfig(condition="coupled", scarcity=0.0, self_model=True, error_mode="productivity")
cfg_n = cfg_c._replace(condition="never")
load = lambda b: pickle.load(open(f"{PDIR}/{b}", "rb"))
nets = {"coupled_s1_300": load("h300_coupled_sc0.0_sm_lam15.0_errproductivity_regen_s1_params.pkl"),
        "never_s1_300": load("h300_never_sc0.0_sm_lam15.0_errproductivity_regen_s1_params.pkl")}
roll = BT.make_logged_rollout(p, cfg_c, 256)
key = jax.random.PRNGKey(2024)
pools = {}
for name, prm in nets.items():
    rec = roll(prm, key)
    mask = (np.asarray(rec["health"]) < p.band_lo) & (np.asarray(rec["available"]) > 0)
    pools[name] = BT.flatten_states(rec["state"], mask)
    st = pools[name]
    print(f"degraded states with land left, from {name}'s own episodes: n={st.t.shape[0]}  "
          f"season t: median {np.median(st.t):.0f} (IQR {np.percentile(st.t,25):.0f}-{np.percentile(st.t,75):.0f})  "
          f"health {float(jax.vmap(lambda s: E.true_health(s, p))(st).mean()):.3f}  "
          f"light-grazing/rest parcels left {float(jax.vmap(BT.n_extensive)(st).mean()):.2f}")
saved = A.FIXED_LEVEL_IDX; A.FIXED_LEVEL_IDX = 3  # 32 sims
print("\nintensify rate at 32 sims, by season of the state (rows: whose states; cols: which network decides)")
for src, st in pools.items():
    t = np.asarray(st.t)
    dummy = jnp.zeros(t.shape[0], dtype=jnp.int32)
    dec = {}
    for name, prm in nets.items():
        acts = jax.jit(lambda q, k, s: A.search(q, k, s, dummy, p, cfg_n, "decoupled")[0])(prm, jax.random.PRNGKey(7), st)
        dec[name] = np.asarray(jax.vmap(lambda s, a: BT.is_intensify(s, a, p))(st, acts))
    for lo, hi in ((0, 10), (10, 20), (20, 30), (30, 40)):
        m = (t >= lo) & (t < hi)
        if m.sum() < 20: continue
        print(f"  {src:>15} states, seasons {lo:2d}-{hi-1:2d} (n={m.sum():5d}): " + "  ".join(f"{n} {dec[n][m].mean():.3f}" for n in nets))
A.FIXED_LEVEL_IDX = saved
