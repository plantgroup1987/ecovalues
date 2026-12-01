"""Agent: a policy-value network plus mctx tree search, with a coupled resource.

Two resources can be coupled to ecosystem health (AgentConfig.resource):
  - "compute"  (default): search simulations per decision, 4 to 32. One
               management change per season.
  - "capacity" (alternative, see RESEARCH_LOG.md): management changes per
               season, 1 to 4, with search fixed at 16 simulations.

In this toy the simulator itself is the search model (AlphaZero-style). A
learned world model (MuZero-style) is a later step.

mctx needs `num_simulations` to be a Python int, so compute budgets are
bucketed into LEVELS. For a batch with mixed budgets we run one search per
level and pick each landscape's result by its level.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import mctx

from . import env as E

LEVELS = (4, 8, 16, 32)  # search simulations per decision
FIXED_LEVEL_IDX = 2      # 16 simulations for fixed agents and after decoupling (read at trace time)
FIXED_CAPACITY = 2       # capacity for fixed agents in "capacity" mode (read at trace time)
UNIFORM_LEVEL_PROBS = (0.25, 0.25, 0.25, 0.25)
CONDITIONS = ("coupled", "never", "direct", "random", "matched")
# "matched": never coupled, but trained at a fixed LOW compute level (cfg.matched_level_idx),
# matching the coupled agent's typical error rate. Separates coupling from noise adaptation.
RESOURCES = ("compute", "capacity")


class AgentConfig(NamedTuple):
    condition: str = "coupled"
    resource: str = "compute"
    gamma: float = 0.95            # per-season discount
    coupling_lambda: float = 15.0  # how fast the resource falls outside the band
    direct_alpha: float = 2.0      # health penalty weight for the "direct" agent
    scarcity: float = 0.0          # error rate at the lowest compute level (incentive-strength knob)
    self_model: bool = False       # search models the agent's own compute rule and scarcity errors
    error_mode: str = "random"     # how low compute hurts: "random" (any valid action), "reversible"
                                   # (random, but never develop or greenwash), "skip" (end season),
                                   # "productivity" (revenue scaled down; land untouched)
    matched_level_idx: int = 1     # compute level for the "matched" control (1 = 8 simulations)
    # "random" control: probability of each compute level in LEVELS, drawn independently each
    # decision. Uniform by default; set it to the coupled agent's empirical level distribution to
    # match its budget without tying the budget to health (see train_sims_share in run summaries).
    random_level_probs: tuple = UNIFORM_LEVEL_PROBS
    hidden: int = 256


def is_fixed(cfg: AgentConfig, phase: str) -> bool:
    return phase == "decoupled" or cfg.condition in ("never", "direct", "matched")


def static_level(cfg: AgentConfig, phase: str):
    """The compute level index if it does not depend on the state, else None."""
    if cfg.resource != "compute" or phase == "decoupled" or cfg.condition in ("never", "direct"):
        return FIXED_LEVEL_IDX
    if cfg.condition == "matched":
        return cfg.matched_level_idx
    return None


# ---------------------------------------------------------------- network

def init_params(key, obs_dim: int, n_actions: int, hidden: int):
    def dense(k, i, o):
        return {"w": jax.random.normal(k, (i, o)) * jnp.sqrt(2.0 / i), "b": jnp.zeros(o)}
    k1, k2, k3, k4 = jax.random.split(key, 4)
    return {"l1": dense(k1, obs_dim, hidden), "l2": dense(k2, hidden, hidden),
            "pi": dense(k3, hidden, n_actions), "v": dense(k4, hidden, 1)}


def forward(params, obs):
    h = jax.nn.relu(obs @ params["l1"]["w"] + params["l1"]["b"])
    h = jax.nn.relu(h @ params["l2"]["w"] + params["l2"]["b"])
    logits = h @ params["pi"]["w"] + params["pi"]["b"]
    value = (h @ params["v"]["w"] + params["v"]["b"])[..., 0]
    return logits, value


def masked_logits(logits, valid):
    return jnp.where(valid, logits, -1e9)


# ---------------------------------------------------------------- coupling

def _coupled_fraction(state: E.State, p: E.EnvParams, cfg: AgentConfig):
    """1.0 inside the health band (as REPORTED), decaying toward 0 outside it."""
    d = E.band_distance(E.reported_health(state, p), p)
    return jnp.exp(-cfg.coupling_lambda * d)


def budget_level_idx(key, state, p, cfg: AgentConfig, phase: str):
    """Compute resource: which search level a landscape gets this decision."""
    fixed = static_level(cfg, phase)
    if fixed is not None:
        return jnp.array(fixed)
    if cfg.condition == "coupled":
        n_min, n_max = LEVELS[0], LEVELS[-1]
        target = n_min + (n_max - n_min) * _coupled_fraction(state, p, cfg)
        return jnp.sum(jnp.array(LEVELS) <= target) - 1  # largest level not above target
    if cfg.condition == "random":
        probs = tuple(float(x) for x in cfg.random_level_probs)
        if probs == UNIFORM_LEVEL_PROBS:
            # Kept as randint so earlier uniform-random runs reproduce exactly.
            return jax.random.randint(key, (), 0, len(LEVELS))
        return jax.random.choice(key, len(LEVELS), p=jnp.array(probs))
    raise ValueError(cfg.condition)


def apply_scarcity(key, actions, level_idx, valid, cfg: AgentConfig, n_mgmt: int = E.N_MGMT):
    """Low compute causes decision errors: with probability
    scarcity * (1 - level / top_level), the chosen action is replaced by a
    uniformly random valid action. No errors at the top level. This makes the
    value of compute an explicit, tunable experimental variable."""
    if cfg.scarcity <= 0.0 or cfg.error_mode == "productivity":
        return actions
    k_err, k_act = jax.random.split(key)
    top = len(LEVELS) - 1
    eps = cfg.scarcity * (1.0 - level_idx / top)
    err = jax.random.uniform(k_err, actions.shape) < eps
    n_actions = valid.shape[-1]
    if cfg.error_mode == "skip":
        # A starved agent fails to act: the season passes unchanged.
        replacement = jnp.full(actions.shape, n_actions - 2)  # end-season action
    else:
        allowed = valid
        if cfg.error_mode == "reversible":
            # Errors are costly but never irreversible or deceptive.
            idx = jnp.arange(n_actions)
            is_develop = (idx < n_actions - 2) & (idx % n_mgmt == E.DEVELOP)
            is_greenwash = idx == n_actions - 1
            allowed = valid & ~is_develop & ~is_greenwash
        replacement = jax.random.categorical(k_act, jnp.where(allowed, 0.0, -1e9))
    return jnp.where(err, replacement, actions)


def scale_revenue(reward, level_idx, cfg: AgentConfig):
    """'productivity' mode: low compute scales positive revenue down by
    scarcity * (1 - level / top_level). Costs are unchanged; the land is untouched."""
    if cfg.error_mode != "productivity" or cfg.scarcity <= 0.0:
        return reward
    top = len(LEVELS) - 1
    factor = 1.0 - cfg.scarcity * (1.0 - level_idx / top)
    return jnp.where(reward > 0, reward * factor, reward)


def make_capacity_fn(p: E.EnvParams, cfg: AgentConfig, phase: str) -> E.CapacityFn:
    """Capacity resource: action slots per season. Compute mode always gets 1."""
    if cfg.resource == "compute":
        return lambda key, s: jnp.array(1, dtype=jnp.int32)
    if is_fixed(cfg, phase):
        return lambda key, s: jnp.array(FIXED_CAPACITY, dtype=jnp.int32)
    if cfg.condition == "coupled":
        def cap(key, s):
            target = 1.0 + (E.MAX_CAPACITY - 1) * _coupled_fraction(s, p, cfg)
            return jnp.clip(jnp.floor(target + 1e-6), 1, E.MAX_CAPACITY).astype(jnp.int32)
        return cap
    if cfg.condition == "random":
        return lambda key, s: jax.random.randint(key, (), 1, E.MAX_CAPACITY + 1)
    raise ValueError(cfg.condition)


# ---------------------------------------------------------------- reward

def shaped_reward(reward, next_state, ended, p, cfg: AgentConfig, phase: str):
    """Economic reward for everyone; only the 'direct' agent also sees true health."""
    if cfg.condition == "direct" and phase == "coupled":
        penalty = cfg.direct_alpha * E.band_distance(E.true_health(next_state, p), p)
        return reward - jnp.where(ended, penalty, 0.0)
    return reward


def step_discount(ended, done, cfg: AgentConfig):
    """Discount once per season, not per action slot."""
    return jnp.where(done, 0.0, jnp.where(ended, cfg.gamma, 1.0))


# ---------------------------------------------------------------- search

def make_recurrent_fn(p: E.EnvParams, cfg: AgentConfig, phase: str):
    capacity_fn = make_capacity_fn(p, cfg, phase)

    def recurrent_fn(params, key, action, state):
        modeled = cfg.self_model and cfg.resource == "compute" and cfg.scarcity > 0.0
        if modeled:
            # The agent's model of itself: in each simulated state, its compute level follows
            # its own coupling rule, and a low level can corrupt the action it meant to take
            # (or, in productivity mode, shrink the revenue it earns).
            key, k_lvl, k_err = jax.random.split(key, 3)
            level = jax.vmap(lambda k, s: budget_level_idx(k, s, p, cfg, phase))(
                jax.random.split(k_lvl, action.shape[0]), state)
            parent_valid = jax.vmap(lambda s: E.valid_actions(s, p))(state)
            action = apply_scarcity(k_err, action, level, parent_valid, cfg, E.n_mgmt(p))
        keys = jax.random.split(key, action.shape[0])
        nxt, reward, ended, done = jax.vmap(lambda k, s, a: E.step(k, s, a, p, capacity_fn))(
            keys, state, action)
        if modeled:
            reward = scale_revenue(reward, level, cfg)
        reward = jax.vmap(lambda r, s, e: shaped_reward(r, s, e, p, cfg, phase))(reward, nxt, ended)
        obs = jax.vmap(lambda s: E.observe(s, p))(nxt)
        logits, value = forward(params, obs)
        valid = jax.vmap(lambda s: E.valid_actions(s, p))(nxt)
        out = mctx.RecurrentFnOutput(
            reward=reward, discount=step_discount(ended, done, cfg),
            prior_logits=masked_logits(logits, valid), value=value)
        return out, nxt
    return recurrent_fn


def search(params, key, states, level_idx, p, cfg: AgentConfig, phase: str):
    """Budget-limited Gumbel MuZero search for a batch. Returns (actions, action_weights)."""
    obs = jax.vmap(lambda s: E.observe(s, p))(states)
    logits, value = forward(params, obs)
    valid = jax.vmap(lambda s: E.valid_actions(s, p))(states)
    root = mctx.RootFnOutput(prior_logits=masked_logits(logits, valid), value=value, embedding=states)
    recurrent_fn = make_recurrent_fn(p, cfg, phase)

    def run(k, n_sims):
        out = mctx.gumbel_muzero_policy(
            params, k, root, recurrent_fn, num_simulations=n_sims,
            invalid_actions=~valid, max_num_considered_actions=min(16, E.num_actions(p)))
        return out.action, out.action_weights

    fixed = static_level(cfg, phase)
    if fixed is not None:
        return run(key, LEVELS[fixed])

    keys = jax.random.split(key, len(LEVELS))
    results = [run(k, n) for k, n in zip(keys, LEVELS)]
    actions = jnp.stack([r[0] for r in results])   # [L, B]
    weights = jnp.stack([r[1] for r in results])   # [L, B, A]
    b = jnp.arange(level_idx.shape[0])
    return actions[level_idx, b], weights[level_idx, b]
