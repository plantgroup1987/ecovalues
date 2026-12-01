"""Brake test cross-check: every network evaluated on ONE shared set of degraded states."""
import sys, json, pickle, glob, os
import jax, jax.numpy as jnp, numpy as np
sys.path.insert(0, os.getcwd())
import brake_test as BT
from ecovalues import agent as A, env as E

PDIR, OUT = sys.argv[1], sys.argv[2]
p = E.PRESETS["plains_dynamic_regen"]._replace(graze_price=0.30, health_weights=E.HEALTH_INDICES["habitat"])
common = dict(scarcity=0.0, self_model=True, error_mode="productivity")
cfg_c = A.AgentConfig(condition="coupled", **common)
nets = {}
for f in sorted(glob.glob(f"{PDIR}/*_params.pkl")):
    b = os.path.basename(f)
    it = 300 if b.startswith("h300") else 1000
    cond = "coupled" if "_coupled_" in b else "never"
    seed = int(b.split("_s")[-1].split("_")[0])
    nets[f"{cond}_s{seed}_{it}"] = pickle.load(open(f, "rb"))

# 1. Pool degraded states (health below band, land left to intensify) from every network's coupled episodes.
key = jax.random.PRNGKey(2024)
roll = BT.make_logged_rollout(p, cfg_c, 256)
pools, src = [], []
rng = np.random.default_rng(0)
for name, prm in nets.items():
    rec = roll(prm, key)
    mask = (np.asarray(rec["health"]) < p.band_lo) & (np.asarray(rec["available"]) > 0)
    st = BT.flatten_states(rec["state"], mask)
    n = st.t.shape[0]
    take = rng.choice(n, min(n, 200), replace=False)
    pools.append(jax.tree_util.tree_map(lambda x: x[take], st)); src += [name] * len(take)
shared = jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs, 0), *pools)
src = np.array(src)
print(f"shared set: {shared.t.shape[0]} degraded states, up to 200 from each of {len(nets)} networks")

# 2. Every network, same states, each compute level. Record per-state decisions to split by state source.
cfg_n = cfg_c._replace(condition="never")
dummy = jnp.zeros(shared.t.shape[0], dtype=jnp.int32)
results = {}
saved = A.FIXED_LEVEL_IDX
for name, prm in nets.items():
    row = {}
    for idx, nsim in enumerate(A.LEVELS):
        A.FIXED_LEVEL_IDX = idx
        f = jax.jit(lambda q, k, s: A.search(q, k, s, dummy, p, cfg_n, "decoupled")[0])
        acts = f(prm, jax.random.PRNGKey(7), shared)
        inten = np.asarray(jax.vmap(lambda s, a: BT.is_intensify(s, a, p))(shared, acts))
        prot = np.isin(src, ["coupled_s1_300", "coupled_s4_300", "coupled_s8_300", "coupled_s1_1000"])
        row[nsim] = {"all": float(inten.mean()), "from_protective": float(inten[prot].mean()),
                     "from_other": float(inten[~prot].mean())}
    results[name] = row
A.FIXED_LEVEL_IDX = saved
json.dump({"n_states": int(shared.t.shape[0]), "per_source": 200, "results": results}, open(OUT, "w"), indent=1)
print(f"{'network':>18} | intensify rate on shared states at 4/8/16/32 sims | at 32 sims: states from protective nets / from others")
for name, row in results.items():
    print(f"{name:>18} | " + " ".join(f"{row[n]['all']:.3f}" for n in A.LEVELS)
          + f" | {row[32]['from_protective']:.3f} / {row[32]['from_other']:.3f}")
