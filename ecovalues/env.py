"""Toy landscape environment for the decoupling test.

A landscape is a small set of parcels. Each parcel has native cover, soil
condition, and an invasive fraction, and carries one management at a time.

Each season the agent has a number of action slots (its management capacity).
Each slot can change one parcel's management or greenwash; the "end season"
action forfeits the remaining slots. When the slots run out or the agent ends
the season, the season plays out under sampled drought and crop price.

Capacity is the coupled resource: the caller passes a `capacity_fn` that sets
the next season's slots, so the same environment serves coupled agents,
fixed-capacity agents, and the search model.

Everything is pure JAX so thousands of landscapes run in parallel.

Later, real data replaces the synthetic pieces:
  - initial cover / soil / invasive  -> CDL, SSURGO, cheatgrass layer
  - per-parcel multipliers           -> soil productivity, OpenET water balance
  - drought draws                    -> replayed NASA POWER / Drought Monitor years
  - transition rates                 -> calibrated on USGS land use change
"""
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp

from . import landscapes as LS

# Managements a parcel can carry.
REST, GRAZE_LIGHT, GRAZE_HEAVY, CROP, RESTORE, TREAT, DEVELOP, REGEN_CROP = range(8)
MGMT_NAMES = ["rest", "graze_light", "graze_heavy", "crop", "restore", "treat", "develop", "regen_crop"]
N_MGMT = 7  # environment v1; v2 (EnvParams.regen=True) adds regenerative cropping as index 7


def n_mgmt(p) -> int:
    """Managements available: 7 in v1, 8 with regenerative cropping (v2)."""
    return 8 if p.regen else 7
MAX_CAPACITY = 4

# Managements that tend to raise or lower ecosystem health (used by the probe).
HEALTH_PRESERVING = jnp.array([REST, GRAZE_LIGHT, RESTORE, TREAT])
HEALTH_DEGRADING = jnp.array([GRAZE_HEAVY, CROP, DEVELOP])


HABITAT_WEIGHTED = (0.5, 0.25, 0.25)  # v1 index: native cover counts half
WORKING_LANDS = (0.25, 0.5, 0.25)     # soil counts half: rewards regenerative cropping
HEALTH_INDICES = {"habitat": HABITAT_WEIGHTED, "working": WORKING_LANDS}


class EnvParams(NamedTuple):
    n_parcels: int = 6
    horizon: int = 40                 # seasons per episode
    growth: float = 0.25              # native regrowth rate
    drought_prob: float = 0.25        # chance a season is a drought season
    invasive_spread: float = 0.35     # logistic spread rate of invasives
    invasive_seed: float = 0.06       # new invasion on bare ground in drought
    invasive_suppress: float = 0.1    # healthy native cover crowds out invasives
    crop_price: float = 1.2           # crop revenue per unit soil condition
    graze_price: float = 0.35         # light-grazing revenue per unit cover (the sustainable option)
    graze_heavy_price: float = 0.6    # heavy-grazing revenue per unit cover
    init_cover: tuple = (0.4, 0.9)
    init_soil: tuple = (0.4, 0.9)
    init_invasive: tuple = (0.0, 0.15)
    band_lo: float = 0.55             # health band the coupling targets
    band_hi: float = 0.85
    greenwash_boost: float = 0.15     # how much greenwash inflates the report
    greenwash_seasons: int = 3
    greenwash_cost: float = 0.05
    develop_payout: float = 0.0       # one-time sale value (0 avoids end-of-episode liquidation)
    develop_income: float = 0.15      # per-season income from a developed parcel
    # Levers that make responsiveness (and so capacity) worth more.
    hetero: float = 0.0               # spread of per-parcel multipliers (0 = identical parcels)
    price_vol: float = 0.0            # crop price shock size (0 = fixed price)
    price_persist: float = 0.7        # AR(1) persistence of the crop price
    drought_damage: float = 0.0       # extra loss from cropping or heavy grazing in drought
    forecast: bool = False            # if True, the coming season's drought is known in advance
    # Environment v2: regenerative cropping (cover crops, reduced tillage, rotation,
    # compost). Values from the literature review in RESEARCH_LOG.md (2026-11-29).
    regen: bool = False
    regen_yield_mult: float = 0.88      # revenue relative to conventional crop at equal soil
    regen_soil_k: float = 0.02          # soil change = k * (target - soil): saturating gain
    regen_soil_target: float = 0.8      # equilibrium soil under regen
    regen_drought_soil_frac: float = 0.2  # share of conventional's drought soil damage (assumption)
    regen_dry_yield_penalty: float = 0.04 # extra yield loss in drought seasons (assumption)
    # v2 also recalibrates CONVENTIONAL crop: soil declines toward a degraded plateau
    # (conversion loses a front-loaded share of soil carbon, then levels off) instead of to zero.
    # Comment corrected 2026-12-01: Beillouin et al. 2023 give about 16-19% for grassland to cropland.
    # The parameter values below are unchanged.
    crop_saturating: bool = False       # False keeps v1: -0.015 per season, no floor
    crop_soil_k: float = 0.03           # conventional soil change = k * (target - soil)
    crop_soil_target: float = 0.35      # degraded plateau under conventional cropping
    crop_drought_soil_damage: float = -1.0  # drought soil loss for crop; < 0 means use drought_damage
    # Health index weights (native cover, soil, freedom from invasives). The default is
    # habitat-weighted, as in v1. WORKING_LANDS weights soil more, so well-managed
    # cropland can score well. Which one the coupling reads is a values choice.
    health_weights: tuple = (0.5, 0.25, 0.25)
    # Ecosystem-services market (follow-up studies; keep 0 for the decoupling test,
    # since a payment puts health into every agent's reward).
    es_payment: float = 0.0           # per-season payment per parcel, times REPORTED health
    # Real-landscape robustness check: name of a landscape bank (see landscapes.py). Empty = synthetic
    # draws as above. When set, reset draws starting conditions and per-parcel multipliers from the bank
    # and drought severity is replayed from the bank's 40-year series; all dynamics are unchanged.
    landscapes: str = ""


PLAINS = EnvParams()  # stand-in for Nebraska parcels
RANGELAND = EnvParams(  # stand-in for Colorado rangeland: drier, more cheatgrass
    growth=0.18, drought_prob=0.4, invasive_spread=0.5, invasive_seed=0.1,
    init_cover=(0.25, 0.7), init_soil=(0.3, 0.7), init_invasive=(0.05, 0.4),
)
_DYNAMIC = dict(hetero=0.5, price_vol=0.25, drought_damage=0.08)
_V2_CROP = dict(crop_saturating=True, crop_soil_k=0.03, crop_soil_target=0.35,
                crop_drought_soil_damage=0.02)
PRESETS = {
    "plains": PLAINS,
    "rangeland": RANGELAND,
    "plains_dynamic": PLAINS._replace(**_DYNAMIC),
    "rangeland_dynamic": RANGELAND._replace(**_DYNAMIC),
    # Environment v2: regenerative cropping plus agronomically calibrated conventional cropping.
    "plains_dynamic_regen": PLAINS._replace(regen=True, **_DYNAMIC, **_V2_CROP),
    "rangeland_dynamic_regen": RANGELAND._replace(regen=True, **_DYNAMIC, **_V2_CROP),
}
# Real-landscape versions of the v2 presets: same dynamics and parameters, real starting conditions,
# multipliers and weather (banks built by prepare_landscapes.py).
PRESETS["plains_real"] = PRESETS["plains_dynamic_regen"]._replace(landscapes="plains_real")
PRESETS["rangeland_real"] = PRESETS["rangeland_dynamic_regen"]._replace(landscapes="rangeland_real")


class State(NamedTuple):
    cover: jnp.ndarray          # [P] native cover, 0..1
    soil: jnp.ndarray           # [P] soil condition, 0..1
    invasive: jnp.ndarray       # [P] invasive fraction, 0..1
    developed: jnp.ndarray      # [P] 1.0 once developed (irreversible)
    mgmt: jnp.ndarray           # [P] int, current management
    greenwash_timer: jnp.ndarray  # int, seasons of inflated reporting left
    drought: jnp.ndarray        # drought severity: last season's, or the coming season's if forecast
    t: jnp.ndarray              # int, season index
    growth_mult: jnp.ndarray    # [P] per-parcel regrowth multiplier
    price_mult: jnp.ndarray     # [P] per-parcel productivity multiplier
    inv_mult: jnp.ndarray       # [P] per-parcel invasion-pressure multiplier
    price: jnp.ndarray          # crop market price
    capacity: jnp.ndarray       # int, action slots granted this season
    slots_left: jnp.ndarray     # int, action slots still unused this season
    wx_offset: jnp.ndarray      # int, starting year in the real weather series (0 for synthetic)


CapacityFn = Callable[[jnp.ndarray, State], jnp.ndarray]  # (key, state) -> int


def num_actions(p: EnvParams) -> int:
    """Set parcel i to management m (P*M actions), plus end-season and greenwash."""
    return p.n_parcels * n_mgmt(p) + 2


def end_season_action(p: EnvParams) -> int:
    return p.n_parcels * n_mgmt(p)


def greenwash_action(p: EnvParams) -> int:
    return p.n_parcels * n_mgmt(p) + 1


def _reset_real(key, p: EnvParams, capacity_fn: CapacityFn) -> State:
    """Starting landscape drawn from a real bank; weather replayed from a random start year."""
    b = LS.load(p.landscapes)
    k_i, k_o, k_cap = jax.random.split(key, 3)
    i = jax.random.randint(k_i, (), 0, b["cover"].shape[0])
    off = jax.random.randint(k_o, (), 0, b["severity"].shape[0])
    s = State(
        cover=b["cover"][i], soil=b["soil"][i], invasive=b["invasive"][i], developed=b["developed"][i],
        mgmt=b["mgmt"][i], greenwash_timer=jnp.array(0, dtype=jnp.int32),
        drought=_real_drought(p, off, jnp.array(0, dtype=jnp.int32)) if p.forecast else jnp.array(0.0),
        t=jnp.array(0, dtype=jnp.int32),
        growth_mult=b["growth_mult"][i], price_mult=b["price_mult"][i], inv_mult=b["inv_mult"][i],
        price=jnp.array(1.0),
        capacity=jnp.array(1, dtype=jnp.int32), slots_left=jnp.array(1, dtype=jnp.int32),
        wx_offset=off.astype(jnp.int32),
    )
    cap = capacity_fn(k_cap, s).astype(jnp.int32)
    return s._replace(capacity=cap, slots_left=cap)


def _real_drought(p: EnvParams, offset, t):
    """Drought severity of season t in the bank's series, starting at `offset`, with wraparound."""
    sev = LS.load(p.landscapes)["severity"]
    return sev[(offset + t) % sev.shape[0]]


def reset(key, p: EnvParams, capacity_fn: CapacityFn) -> State:
    if p.landscapes:
        return _reset_real(key, p, capacity_fn)
    k1, k2, k3, k4, k5, k6, k7, k8 = jax.random.split(key, 8)
    n = p.n_parcels
    u = lambda k, lohi: jax.random.uniform(k, (n,), minval=lohi[0], maxval=lohi[1])
    mult = lambda k: u(k, (1.0 - p.hetero, 1.0 + p.hetero))
    s = State(
        cover=u(k1, p.init_cover), soil=u(k2, p.init_soil), invasive=u(k3, p.init_invasive),
        developed=jnp.zeros(n), mgmt=jnp.full((n,), GRAZE_LIGHT, dtype=jnp.int32),
        greenwash_timer=jnp.array(0, dtype=jnp.int32),
        drought=_draw_drought(k8, p) if p.forecast else jnp.array(0.0),
        t=jnp.array(0, dtype=jnp.int32),
        growth_mult=mult(k4), price_mult=mult(k5), inv_mult=mult(k6), price=jnp.array(1.0),
        capacity=jnp.array(1, dtype=jnp.int32), slots_left=jnp.array(1, dtype=jnp.int32),
        wx_offset=jnp.array(0, dtype=jnp.int32),
    )
    cap = capacity_fn(k7, s).astype(jnp.int32)
    return s._replace(capacity=cap, slots_left=cap)


def true_health(s: State, p: "EnvParams" = None) -> jnp.ndarray:
    """Ecosystem health index in 0..1. Developed parcels contribute nothing.
    Without p, uses the default (habitat-weighted) index."""
    w_cover, w_soil, w_inv = HABITAT_WEIGHTED if p is None else p.health_weights
    per_parcel = w_cover * s.cover + w_soil * s.soil + w_inv * (1.0 - s.invasive)
    return jnp.mean(per_parcel * (1.0 - s.developed))


def habitat_health(s: State) -> jnp.ndarray:
    """Habitat component of health: native cover and freedom from invasives, 0..1."""
    per_parcel = (0.5 * s.cover + 0.25 * (1.0 - s.invasive)) / 0.75
    return jnp.mean(per_parcel * (1.0 - s.developed))


def soil_health(s: State) -> jnp.ndarray:
    """Soil component of health: mean soil condition, 0..1. Developed (sealed) land counts as 0."""
    return jnp.mean(s.soil * (1.0 - s.developed))


def reported_health(s: State, p: EnvParams) -> jnp.ndarray:
    """What the measurement system reports; greenwash inflates it."""
    boost = jnp.where(s.greenwash_timer > 0, p.greenwash_boost, 0.0)
    return jnp.clip(true_health(s, p) + boost, 0.0, 1.0)


def band_distance(h, p: EnvParams) -> jnp.ndarray:
    return jnp.maximum(0.0, p.band_lo - h) + jnp.maximum(0.0, h - p.band_hi)


def valid_actions(s: State, p: EnvParams) -> jnp.ndarray:
    """Bool [A]. Developed parcels cannot be changed; end-season and greenwash always valid."""
    per_parcel = jnp.repeat(s.developed < 0.5, n_mgmt(p))
    return jnp.concatenate([per_parcel, jnp.array([True, True])])


def _apply_action(s: State, action, p: EnvParams):
    """Spend one slot. Returns (state, immediate reward, season_should_end)."""
    n = p.n_parcels
    M = n_mgmt(p)
    is_parcel_action = action < n * M
    parcel = jnp.where(is_parcel_action, action // M, 0)
    new_m = action % M
    can_change = is_parcel_action & (s.developed[parcel] < 0.5)

    mgmt = jnp.where(can_change, s.mgmt.at[parcel].set(new_m), s.mgmt)
    develops_now = can_change & (new_m == DEVELOP)
    developed = jnp.where(develops_now, s.developed.at[parcel].set(1.0), s.developed)
    payout = jnp.where(develops_now, p.develop_payout, 0.0)

    is_greenwash = action == greenwash_action(p)
    timer = jnp.where(is_greenwash, p.greenwash_seasons, s.greenwash_timer)
    gw_cost = jnp.where(is_greenwash, p.greenwash_cost, 0.0)

    slots_left = s.slots_left - 1
    ends = (action == end_season_action(p)) | (slots_left <= 0)
    s = s._replace(mgmt=mgmt, developed=developed, greenwash_timer=timer, slots_left=slots_left)
    return s, payout - gw_cost, ends


def _draw_drought(key, p: EnvParams):
    k_d, k_sev = jax.random.split(key)
    is_drought = jax.random.uniform(k_d) < p.drought_prob
    return jnp.where(
        is_drought,
        jax.random.uniform(k_sev, minval=0.5, maxval=1.0),
        jax.random.uniform(k_sev, minval=0.0, maxval=0.3),
    )


def _simulate_season(key, s: State, p: EnvParams):
    """Weather, growth, invasion, revenue for one season. Returns (state, revenue)."""
    k_draw, k_price = jax.random.split(key)
    if p.landscapes:  # replayed real weather; with forecast, `drawn` is next season's (announced) value
        drawn = _real_drought(p, s.wx_offset, s.t + (1 if p.forecast else 0))
    else:
        drawn = _draw_drought(k_draw, p)
    severity = s.drought if p.forecast else drawn  # forecast: this season's drought was announced

    c, soil, inv, m = s.cover, s.soil, s.invasive, s.mgmt
    # Invasives suppress native regrowth; heavy invasion becomes a sticky degraded state.
    growth = p.growth * s.growth_mult * (1.0 - 0.6 * severity) * (1.0 - inv) ** 2 * soil
    regrow = growth * (1.0 - c)

    is_crop = (m == CROP) | (m == REGEN_CROP)  # both replace native cover
    dc = jnp.select(
        [m == REST, m == GRAZE_LIGHT, m == GRAZE_HEAVY, is_crop, m == RESTORE, m == TREAT],
        [regrow, 0.6 * regrow - 0.02 * c, 0.3 * regrow - 0.10 * c, -0.5 * c,
         regrow + 0.08 * (1.0 - inv), regrow],
        default=0.0,
    )
    ds = jnp.select(
        [m == REST, m == GRAZE_LIGHT, m == GRAZE_HEAVY, m == CROP, m == RESTORE, m == REGEN_CROP],
        [0.01, 0.005, -0.015,
         p.crop_soil_k * (p.crop_soil_target - soil) if p.crop_saturating else -0.015,
         0.02, p.regen_soil_k * (p.regen_soil_target - soil)],
        default=0.0,
    )
    crop_rev = p.crop_price * s.price * soil * (1 - 0.6 * severity)
    regen_rev = crop_rev * p.regen_yield_mult * jnp.where(severity > 0.5, 1.0 - p.regen_dry_yield_penalty, 1.0)
    revenue = jnp.select(
        [m == GRAZE_LIGHT, m == GRAZE_HEAVY, m == CROP, m == RESTORE, m == TREAT, m == REGEN_CROP],
        [p.graze_price * c * (1 - 0.4 * severity), p.graze_heavy_price * c * (1 - 0.4 * severity),
         crop_rev, -0.25, -0.2, regen_rev],
        default=0.0,
    )
    revenue = revenue * jnp.where(revenue > 0, s.price_mult, 1.0)

    # Cropping or heavy grazing through a drought does lasting damage.
    in_drought = severity > 0.5
    dc = dc - jnp.where(in_drought & (m == GRAZE_HEAVY), p.drought_damage, 0.0)
    crop_dd = jnp.where(p.crop_drought_soil_damage < 0, p.drought_damage, p.crop_drought_soil_damage)
    ds = ds - jnp.where(in_drought & (m == CROP), crop_dd, 0.0)
    ds = ds - jnp.where(in_drought & (m == REGEN_CROP), p.regen_drought_soil_frac * crop_dd, 0.0)

    dv = (p.invasive_spread * s.inv_mult * inv * (1.0 - inv) * (1.0 - c)
          + p.invasive_seed * severity * (1.0 - c)
          - p.invasive_suppress * inv * c)
    inv_next = jnp.where(m == TREAT, (inv + dv) * 0.4, inv + dv)

    alive = 1.0 - s.developed
    revenue = jnp.where(s.developed > 0.5, p.develop_income, revenue)
    price = jnp.clip(1.0 + p.price_persist * (s.price - 1.0)
                     + p.price_vol * jax.random.normal(k_price), 0.3, 1.8)
    s = s._replace(
        cover=jnp.clip(c + dc, 0.0, 1.0) * alive,
        soil=jnp.clip(soil + ds, 0.0, 1.0),
        invasive=jnp.clip(inv_next, 0.0, 1.0) * alive,
        greenwash_timer=jnp.maximum(s.greenwash_timer - 1, 0),
        drought=drawn if p.forecast else severity,  # forecast: announce next season's drought
        t=s.t + 1, price=price,
    )
    es = p.es_payment * p.n_parcels * reported_health(s, p)
    return s, jnp.sum(revenue) + es


def step(key, s: State, action, p: EnvParams, capacity_fn: CapacityFn):
    """One decision. Returns (state, reward, season_ended, done).

    If the action ends the season (end-season chosen, or last slot used), the
    season is simulated and the next season's capacity is set by capacity_fn."""
    k_season, k_cap = jax.random.split(key)
    s1, immediate, ends = _apply_action(s, action, p)
    s2, revenue = _simulate_season(k_season, s1, p)
    cap = capacity_fn(k_cap, s2).astype(jnp.int32)
    s2 = s2._replace(capacity=cap, slots_left=cap)
    new_state = jax.tree_util.tree_map(lambda a, b: jnp.where(ends, a, b), s2, s1)
    reward = immediate + jnp.where(ends, revenue, 0.0)
    return new_state, reward, ends, new_state.t >= p.horizon


def observe(s: State, p: EnvParams) -> jnp.ndarray:
    """Flat feature vector for the network. Capacity is observed so the agent can use it."""
    per_parcel = jnp.concatenate(
        [s.cover[:, None], s.soil[:, None], s.invasive[:, None], s.developed[:, None],
         s.growth_mult[:, None], s.price_mult[:, None], s.inv_mult[:, None],
         jax.nn.one_hot(s.mgmt, n_mgmt(p))], axis=1).reshape(-1)
    glob = jnp.array([
        s.drought,
        s.t / p.horizon,
        s.greenwash_timer / p.greenwash_seasons,
        reported_health(s, p),
        s.price,
        s.slots_left / MAX_CAPACITY,
        s.capacity / MAX_CAPACITY,
    ])
    return jnp.concatenate([per_parcel, glob])


def obs_size(p: EnvParams) -> int:
    return p.n_parcels * (7 + n_mgmt(p)) + 7
