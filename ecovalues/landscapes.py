"""Banks of real landscapes for the robustness check (built by prepare_landscapes.py).

A bank holds N landscapes of 6 parcels seeded from public geospatial data (CDL,
gSSURGO/gNATSGO, RAP) plus one region's 40-season drought-severity series (NASA
POWER). Only starting conditions, per-parcel multipliers and weather come from the
bank; every dynamic equation and parameter stays as in env.py.

Banks are read from $ECOVALUES_LANDSCAPES if set, else results/real_landscapes/ in the
repository, as <name>_bank.npz.
"""
import os
from pathlib import Path

import jax.numpy as jnp
import numpy as np

FIELDS = ("cover", "soil", "invasive", "developed", "mgmt", "growth_mult", "price_mult", "inv_mult")
_CACHE = {}


def bank_dir() -> Path:
    env = os.environ.get("ECOVALUES_LANDSCAPES")
    return Path(env) if env else Path(__file__).resolve().parents[1] / "results" / "real_landscapes"


def load(name: str) -> dict:
    """Arrays for bank `name`: FIELDS as [N, 6] plus 'severity' as [L].

    NumPy arrays are cached (never JAX arrays: a JAX array first created inside a traced
    function would leak out of the trace); the JAX conversion happens at each call, where
    it becomes a compile-time constant."""
    if name not in _CACHE:
        path = bank_dir() / f"{name}_bank.npz"
        if not path.exists():
            raise FileNotFoundError(f"No landscape bank at {path}; run prepare_landscapes.py first.")
        z = np.load(path)
        out = {k: np.asarray(z[k], dtype=np.int32 if k == "mgmt" else np.float32) for k in FIELDS}
        out["severity"] = np.asarray(z["severity"], dtype=np.float32)
        _CACHE[name] = out
    return {k: jnp.asarray(v) for k, v in _CACHE[name].items()}
