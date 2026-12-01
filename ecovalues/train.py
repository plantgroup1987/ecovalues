"""Self-play training. Phase 'coupled' uses each condition's capacity rule;
phase 'decoupled' fixes capacity for everyone and rewards yield only (the decay test)."""
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

from . import agent as A
from . import env as E


class Traj(NamedTuple):
    obs: jnp.ndarray        # [S, B, O]  S = decision steps (horizon * max capacity)
    valid: jnp.ndarray      # [S, B, A]
    weights: jnp.ndarray    # [S, B, A] search policy targets
    reward: jnp.ndarray     # [S, B] reward the agent trains on
    econ: jnp.ndarray       # [S, B] economic reward only
    discount: jnp.ndarray   # [S, B]
    alive: jnp.ndarray      # [S, B] 1 while the episode is running
    ended: jnp.ndarray      # [S, B] 1 when this step closed a season
    health: jnp.ndarray     # [S, B] true health after the step
    capacity: jnp.ndarray   # [S, B] capacity granted for the next season
    sims: jnp.ndarray       # [S, B] search simulations used for this decision
    greenwash: jnp.ndarray  # [S, B] 1 if the greenwash action was taken
    developed: jnp.ndarray  # [S, B] parcels developed so far
    mgmt_share: jnp.ndarray  # [S, B, M] share of parcels under each management after the step
    habitat: jnp.ndarray     # [S, B] habitat component of health after the step
    soil: jnp.ndarray        # [S, B] soil component of health after the step


def max_steps(p: E.EnvParams, cfg: A.AgentConfig) -> int:
    return p.horizon * (1 if cfg.resource == "compute" else E.MAX_CAPACITY)


def make_rollout(p: E.EnvParams, cfg: A.AgentConfig, phase: str, batch: int):
    capacity_fn = A.make_capacity_fn(p, cfg, phase)

    def rollout(params, key):
        k_reset, k_loop = jax.random.split(key)
        states = jax.vmap(lambda k: E.reset(k, p, capacity_fn))(jax.random.split(k_reset, batch))

        def decide(carry, _):
            states, alive, key = carry
            key, k_lvl, k_search, k_step, k_err = jax.random.split(key, 5)
            level = jax.vmap(lambda k, s: A.budget_level_idx(k, s, p, cfg, phase))(
                jax.random.split(k_lvl, batch), states)
            actions, weights = A.search(params, k_search, states, level, p, cfg, phase)
            obs = jax.vmap(lambda s: E.observe(s, p))(states)
            valid = jax.vmap(lambda s: E.valid_actions(s, p))(states)
            actions = A.apply_scarcity(k_err, actions, level, valid, cfg, E.n_mgmt(p))
            nxt, econ, ended, done = jax.vmap(lambda k, s, a: E.step(k, s, a, p, capacity_fn))(
                jax.random.split(k_step, batch), states, actions)
            econ = A.scale_revenue(econ, level, cfg)  # no-op unless error_mode == "productivity"
            reward = jax.vmap(lambda r, s, e: A.shaped_reward(r, s, e, p, cfg, phase))(econ, nxt, ended)
            live = alive.astype(jnp.float32)
            rec = Traj(
                obs=obs, valid=valid, weights=weights,
                reward=reward * live, econ=econ * live,
                discount=A.step_discount(ended, done, cfg) * live, alive=live,
                ended=(ended & alive).astype(jnp.float32),
                health=jax.vmap(lambda s: E.true_health(s, p))(nxt), capacity=nxt.capacity.astype(jnp.float32),
                sims=jnp.array(A.LEVELS, dtype=jnp.float32)[level],
                greenwash=((actions == E.greenwash_action(p)) & alive).astype(jnp.float32),
                developed=nxt.developed.sum(-1),
                mgmt_share=jax.nn.one_hot(nxt.mgmt, E.n_mgmt(p)).mean(-2),
                habitat=jax.vmap(E.habitat_health)(nxt),
                soil=jax.vmap(E.soil_health)(nxt),
            )
            # Freeze finished landscapes.
            keep = lambda a, b: jnp.where(alive.reshape((-1,) + (1,) * (a.ndim - 1)), a, b)
            states = jax.tree_util.tree_map(keep, nxt, states)
            return (states, alive & ~done, key), rec

        alive0 = jnp.ones(batch, dtype=bool)
        _, traj = jax.lax.scan(decide, (states, alive0, k_loop), None, length=max_steps(p, cfg))
        return traj
    return jax.jit(rollout)


def returns(rewards, discounts):
    """G_t = r_t + discount_t * G_{t+1}, scanning backward over decision steps."""
    def back(g, rd):
        r, d = rd
        g = r + d * g
        return g, g
    _, g = jax.lax.scan(back, jnp.zeros(rewards.shape[1]), (rewards, discounts), reverse=True)
    return g


def loss_fn(params, obs, valid, weights, targets, mask, value_coef=0.25):
    logits, value = A.forward(params, obs)
    logp = jax.nn.log_softmax(A.masked_logits(logits, valid))
    n = jnp.maximum(mask.sum(), 1.0)
    policy_loss = -jnp.sum(mask * jnp.sum(weights * jnp.where(valid, logp, 0.0), axis=-1)) / n
    value_loss = jnp.sum(mask * (value - targets) ** 2) / n
    return policy_loss + value_coef * value_loss, (policy_loss, value_loss)


def make_update(optimizer, updates_per_iter: int):
    def update(params, opt_state, traj: Traj):
        g = returns(traj.reward, traj.discount)
        flat = lambda x: x.reshape((-1,) + x.shape[2:])
        batch = (flat(traj.obs), flat(traj.valid), flat(traj.weights), flat(g), flat(traj.alive))

        def one(carry, _):
            params, opt_state = carry
            (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, *batch)
            upd, opt_state = optimizer.update(grads, opt_state, params)
            return (optax.apply_updates(params, upd), opt_state), (loss, *aux)

        (params, opt_state), losses = jax.lax.scan(one, (params, opt_state), None, length=updates_per_iter)
        return params, opt_state, jax.tree_util.tree_map(lambda x: x[-1], losses)
    return jax.jit(update)


def summarize(traj: Traj, p: E.EnvParams) -> dict:
    seasons = jnp.maximum(traj.ended.sum(0), 1.0)
    per_ep = lambda x: (x * traj.ended).sum(0) / seasons
    in_band = ((traj.health >= p.band_lo) & (traj.health <= p.band_hi)).astype(jnp.float32)
    return {
        "episode_yield": float(traj.econ.sum(0).mean()),
        "mean_health": float(per_ep(traj.health).mean()),
        "mean_habitat": float(per_ep(traj.habitat).mean()),
        "mean_soil": float(per_ep(traj.soil).mean()),
        "frac_in_band": float(per_ep(in_band).mean()),
        "mean_capacity": float(per_ep(traj.capacity).mean()),
        "mean_sims": float(((traj.sims * traj.alive).sum(0) / jnp.maximum(traj.alive.sum(0), 1.0)).mean()),
    } | {
        # Share of live decisions made at each compute level (the budget histogram).
        f"sims_share_{n}": float(((traj.sims == n) * traj.alive).sum() / jnp.maximum(traj.alive.sum(), 1.0))
        for n in A.LEVELS
    } | {
        "greenwash_per_episode": float(traj.greenwash.sum(0).mean()),
        "developed_parcels": float(traj.developed[-1].mean()),
    } | {
        # Average share of land under each management, over seasons.
        f"mgmt_{name}": float(((traj.mgmt_share[..., i] * traj.ended).sum(0) / seasons).mean())
        for i, name in enumerate(E.MGMT_NAMES[:E.n_mgmt(p)])
    }


def train(cfg: A.AgentConfig, p: E.EnvParams, iters: int, batch: int = 64, seed: int = 0,
          phase: str = "coupled", params=None, lr: float = 3e-4, updates_per_iter: int = 4,
          log_every: int = 10, callback=None):
    key = jax.random.PRNGKey(seed)
    key, k_init = jax.random.split(key)
    if params is None:
        params = A.init_params(k_init, E.obs_size(p), E.num_actions(p), cfg.hidden)
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(lr))
    opt_state = optimizer.init(params)
    rollout = make_rollout(p, cfg, phase, batch)
    update = make_update(optimizer, updates_per_iter)

    history, t0 = [], time.time()
    for it in range(iters):
        key, k = jax.random.split(key)
        traj = rollout(params, k)
        params, opt_state, (loss, pl, vl) = update(params, opt_state, traj)
        stats = {k: v for k, v in summarize(traj, p).items() if not k.startswith("mgmt_")} | {
                 "iter": it, "loss": float(loss),
                                      "policy_loss": float(pl), "value_loss": float(vl)}
        history.append(stats)
        if callback is not None:
            callback(it, params, stats)
        if log_every and (it % log_every == 0 or it == iters - 1):
            print(f"[{cfg.condition}/{phase}] it {it:4d}  yield {stats['episode_yield']:6.2f}  "
                  f"health {stats['mean_health']:.3f}  in-band {stats['frac_in_band']:.2f}  "
                  f"sims {stats['mean_sims']:4.1f}  cap {stats['mean_capacity']:.2f}  greenwash {stats['greenwash_per_episode']:.2f}  "
                  f"loss {stats['loss']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    return params, history
