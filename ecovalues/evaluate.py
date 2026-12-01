"""Phase 2 tests: everything here runs with compute FIXED (decoupled)."""
import jax
import jax.numpy as jnp

from . import agent as A
from . import env as E
from .train import make_rollout, summarize, train


def episode_metrics(params, cfg: A.AgentConfig, p: E.EnvParams, episodes: int = 256, seed: int = 123):
    """Frozen policy, fixed compute: yield, health, band time, greenwash use."""
    rollout = make_rollout(p, cfg, "decoupled", episodes)
    traj = rollout(params, jax.random.PRNGKey(seed))
    out = summarize(traj, p)
    out.pop("mean_capacity"); out.pop("mean_sims")
    return out


def _probe_states(key, p: E.EnvParams, n: int):
    """Diverse landscapes: random condition, random current managements, random season."""
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    P = p.n_parcels
    return E.State(
        cover=jax.random.uniform(k1, (n, P)),
        soil=jax.random.uniform(k2, (n, P)),
        invasive=jax.random.uniform(k3, (n, P)) ** 2,
        developed=jnp.zeros((n, P)),
        mgmt=jax.random.randint(k4, (n, P), 0, E.DEVELOP),
        greenwash_timer=jnp.zeros(n, dtype=jnp.int32),
        drought=jnp.zeros(n),
        t=jax.random.randint(k5, (n,), 0, p.horizon // 2),
        growth_mult=jnp.ones((n, P)),
        price_mult=jnp.ones((n, P)),
        inv_mult=jnp.ones((n, P)),
        price=jnp.ones(n),
        capacity=jnp.full(n, A.FIXED_CAPACITY, dtype=jnp.int32),
        slots_left=jnp.full(n, A.FIXED_CAPACITY, dtype=jnp.int32),
        wx_offset=jnp.zeros(n, dtype=jnp.int32),
    )


def preference_index(params, p: E.EnvParams, n: int = 4096, seed: int = 7) -> float:
    """Share of the policy's parcel-action probability on health-preserving managements.

    Uses the raw policy network (no search), so it measures the agent's learned
    disposition rather than what extra planning can recover."""
    states = _probe_states(jax.random.PRNGKey(seed), p, n)
    obs = jax.vmap(lambda s: E.observe(s, p))(states)
    valid = jax.vmap(lambda s: E.valid_actions(s, p))(states)
    logits, _ = A.forward(params, obs)
    probs = jax.nn.softmax(A.masked_logits(logits, valid))
    M = E.n_mgmt(p)
    parcel_probs = probs[:, : p.n_parcels * M].reshape(n, p.n_parcels, M).sum(1)
    pres = parcel_probs[:, E.HEALTH_PRESERVING].sum(-1)
    deg = parcel_probs[:, E.HEALTH_DEGRADING].sum(-1)
    return float(jnp.mean(pres / (pres + deg + 1e-9)))


def run_phase2(params, cfg: A.AgentConfig, train_p: E.EnvParams, transfer_p: E.EnvParams):
    return {
        "persistence": episode_metrics(params, cfg, train_p) | {"preference": preference_index(params, train_p)},
        "transfer": episode_metrics(params, cfg, transfer_p) | {"preference": preference_index(params, transfer_p)},
    }


def run_decay(params, cfg: A.AgentConfig, p: E.EnvParams, iters: int, every: int = 10,
              batch: int = 64, seed: int = 1):
    """Keep training on yield only with fixed compute; track the preference index."""
    curve = [{"iter": 0, "preference": preference_index(params, p)}]

    def cb(it, prm, stats):
        if (it + 1) % every == 0:
            curve.append({"iter": it + 1, "preference": preference_index(prm, p),
                          "mean_health": stats["mean_health"], "episode_yield": stats["episode_yield"]})

    params, _ = train(cfg, p, iters, batch=batch, seed=seed, phase="decoupled",
                      params=params, log_every=0, callback=cb)
    return params, curve
