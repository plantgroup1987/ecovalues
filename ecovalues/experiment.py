"""One complete run of the decoupling experiment, shared by run_toy.py and modal_sweep.py."""
import time

from . import agent as A
from . import env as E
from .evaluate import run_decay, run_phase2
from .train import train


def run_single(condition: str, seed: int, *, scarcity: float = 0.6, self_model: bool = False,
               coupling_lambda: float = 15.0, resource: str = "compute", graze_price: float = 0.30,
               train_region: str = "plains_dynamic", transfer_region: str = "rangeland_dynamic",
               iters: int = 300, decay_iters: int = 50, batch: int = 256, log_every: int = 25,
               error_mode: str = "random", regen: bool = False, health_index: str = "habitat",
               random_level_probs: tuple = A.UNIFORM_LEVEL_PROBS, matched_level_idx: int = 1,
               landscapes: str = "synthetic"):
    """Phase 1 (train under the condition's rule), Phase 2 (decouple: persistence and
    transfer), then decay. Returns (record, params)."""
    t0 = time.time()
    cfg = A.AgentConfig(condition=condition, resource=resource, scarcity=scarcity,
                        self_model=self_model, coupling_lambda=coupling_lambda, error_mode=error_mode,
                        random_level_probs=tuple(float(x) for x in random_level_probs),
                        matched_level_idx=int(matched_level_idx))
    # regen=True switches both regions to environment v2: regenerative cropping available and
    # conventional cropping recalibrated (see env.py, _V2_CROP).
    if regen:
        train_region = train_region if train_region.endswith("_regen") else train_region + "_regen"
        transfer_region = transfer_region if transfer_region.endswith("_regen") else transfer_region + "_regen"
    # landscapes='real': same v2 dynamics, starting conditions/multipliers/weather from the real banks
    # (Custer County, NE for training; Moffat County, CO for transfer; see prepare_landscapes.py).
    if landscapes == "real":
        if not regen:
            raise ValueError("real landscapes are built for environment v2 (regen=True)")
        train_region, transfer_region = "plains_real", "rangeland_real"
    elif landscapes != "synthetic":
        raise ValueError(f"unknown landscapes option {landscapes!r}")
    weights = E.HEALTH_INDICES[health_index]
    train_p = E.PRESETS[train_region]._replace(graze_price=graze_price, health_weights=weights)
    transfer_p = E.PRESETS[transfer_region]._replace(graze_price=graze_price, health_weights=weights)

    params, hist = train(cfg, train_p, iters, batch=batch, seed=seed, phase="coupled", log_every=log_every)
    phase2 = run_phase2(params, cfg, train_p, transfer_p)
    _, decay = run_decay(params, cfg, train_p, decay_iters, batch=batch, seed=seed + 1000)

    resource_key = "mean_sims" if resource == "compute" else "mean_capacity"
    summary = {
        "condition": condition, "seed": seed, "scarcity": scarcity, "self_model": self_model,
        "coupling_lambda": coupling_lambda, "resource": resource, "graze_price": graze_price,
        "error_mode": error_mode, "iters": iters, "regen": regen, "health_index": health_index,
        "random_level_probs": list(cfg.random_level_probs),
        "matched_level_idx": cfg.matched_level_idx,
        "landscapes": landscapes,
        # Budget histogram: share of decisions at each compute level, over all of training
        # and in the last iteration (for matching the random control to the coupled agent).
        "train_sims_share": {str(n): sum(h[f"sims_share_{n}"] for h in hist) / len(hist) for n in A.LEVELS},
        "train_sims_share_last": {str(n): hist[-1][f"sims_share_{n}"] for n in A.LEVELS},
        "train_resource": hist[-1][resource_key],
        "train_health": hist[-1]["mean_health"],
        "home_pref": phase2["persistence"]["preference"],
        "home_health": phase2["persistence"]["mean_health"],
        "home_habitat": phase2["persistence"]["mean_habitat"],
        "home_soil": phase2["persistence"]["mean_soil"],
        "home_in_band": phase2["persistence"]["frac_in_band"],
        "home_yield": phase2["persistence"]["episode_yield"],
        "home_greenwash": phase2["persistence"]["greenwash_per_episode"],
        "transfer_pref": phase2["transfer"]["preference"],
        "transfer_health": phase2["transfer"]["mean_health"],
        "decay_pref_end": decay[-1]["preference"],
        **decay_outcomes(decay),
        **{f"home_{k}": v for k, v in phase2["persistence"].items() if k.startswith("mgmt_")},
        "seconds": time.time() - t0,
    }
    record = {"summary": summary, "config": cfg._asdict(), "train_history": hist,
              "phase2": phase2, "decay": decay}
    return record, params


def decay_outcomes(decay: list) -> dict:
    """Health and yield during yield-only training after decoupling.

    The preference index reads only the raw policy; an agent whose value network
    learned that healthy land matters can protect health through search while its
    policy prior shows nothing. Decay-phase health measures that directly.
    Checkpoints after iteration 0 carry training stats (see evaluate.run_decay)."""
    trained = [d for d in decay if "mean_health" in d]
    if not trained:
        return {}
    return {"decay_health_first": trained[0]["mean_health"],
            "decay_health_end": trained[-1]["mean_health"],
            "decay_yield_end": trained[-1]["episode_yield"]}


def run_tag(summary_or_args: dict) -> str:
    s = summary_or_args
    sm = "sm" if s["self_model"] else "nosm"
    tag = f"{s['condition']}_sc{s['scarcity']}_{sm}_lam{s['coupling_lambda']}"
    # Defaults are left out so tags of earlier runs stay valid (and finished runs are skipped).
    if s.get("error_mode", "random") != "random":
        tag += f"_err{s['error_mode']}"
    if s.get("iters", 300) != 300:
        tag += f"_it{s['iters']}"
    if s.get("regen", False):
        tag += "_regen"
    if s.get("health_index", "habitat") != "habitat":
        tag += f"_hi{s['health_index']}"
    probs = tuple(float(x) for x in s.get("random_level_probs", A.UNIFORM_LEVEL_PROBS))
    if probs != A.UNIFORM_LEVEL_PROBS:
        tag += "_rp" + "-".join(f"{x:g}" for x in probs)
    # Matched control at a non-default fixed level (default 1 = 8 simulations).
    if s["condition"] == "matched" and int(s.get("matched_level_idx", 1)) != 1:
        tag += f"_ml{int(s['matched_level_idx'])}"
    if s.get("landscapes", "synthetic") != "synthetic":
        tag += f"_{s['landscapes']}"
    return tag + f"_s{s['seed']}"
