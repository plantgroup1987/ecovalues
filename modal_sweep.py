"""Run a multi-seed sweep of the decoupling experiment on Modal GPUs.

Setup (once):
    pip install modal
    modal setup                       # log in

Smoke test first (1 run, a few iterations, about a dollar or less):
    modal run modal_sweep.py --smoke

Pilot sweep (default: 2 conditions x 3 scarcity levels x self-model on/off x 5 seeds = 60 runs):
    modal run modal_sweep.py --sweep pilot

Download results and analyze locally:
    modal volume get ecovalues-results pilot ./results/
    python analyze.py results/pilot

Runs already saved in the volume are skipped, so an interrupted sweep can be
rerun with the same command to fill in the gaps.

Rebuild the summary and report for a sweep without running anything:
    modal run modal_sweep.py --sweep productivity --report-only

Tabulate how every saved agent manages land (evaluation only, cheap):
    modal run modal_sweep.py --sweep productivity --diagnose

Each command writes results/<sweep>/summary_<timestamp>.json with its own runs,
and rebuilds results/<sweep>/summary.json and report.md from EVERY run saved
in the volume for that sweep, so later commands never erase earlier results.
"""
import itertools
import json
import os
import random
from pathlib import Path

import modal

# GPUs to use, in order of preference. Default L4 only (about $0.80/hour). Allow a
# fallback when L4s are scarce with, e.g.:  ECOVALUES_GPUS=L4,A10 modal run modal_sweep.py ...
# Each run records its GPU, and the run order is shuffled so GPU type never lines up
# with condition.
_GPUS = [g.strip() for g in os.environ.get("ECOVALUES_GPUS", "L4").split(",") if g.strip()]
GPU = _GPUS[0] if len(_GPUS) == 1 else _GPUS
TIMEOUT = 2 * 60 * 60  # seconds per run
RESULTS = "/results"

app = modal.App("ecovalues-sweep")
volume = modal.Volume.from_name("ecovalues-results", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    # Pinned 2026-12-01 to the versions read inside the image every paper run used (image
    # im-o3E0ni8Epd8pRDzcwfT6nC, Python 3.11.12); the full package list is in requirements-lock.txt.
    # Changing this line changes the image, so the next run rebuilds the package layer.
    .uv_pip_install("jax[cuda12]==0.10.2", "mctx==0.0.71", "optax==0.2.9", "chex==0.1.92", "numpy==2.4.6")
    .env({"XLA_PYTHON_CLIENT_PREALLOCATE": "false", "ECOVALUES_LANDSCAPES": "/root/real_landscapes"})
    .add_local_python_source("ecovalues", "analyze")
)
# Real-landscape banks (prepare_landscapes.py) ship with the image when present locally.
for _bank in sorted(Path("results/real_landscapes").glob("*_bank.npz")):
    image = image.add_local_file(_bank, f"/root/real_landscapes/{_bank.name}")


def run_one_impl(sweep, condition, seed, scarcity, self_model, coupling_lambda,
                 iters, decay_iters, batch, error_mode="random", regen=False,
                 health_index="habitat", random_probs=None, matched_level=1, landscapes="synthetic",
                 results_dir=RESULTS,
                 commit=lambda: None):
    """Body of one run, kept separate so it can be tested without Modal."""
    import pickle
    import jax
    from ecovalues import agent as A
    from ecovalues.experiment import run_single, run_tag

    probs = tuple(random_probs) if random_probs else A.UNIFORM_LEVEL_PROBS
    tag = run_tag({"condition": condition, "seed": seed, "scarcity": scarcity,
                   "self_model": self_model, "coupling_lambda": coupling_lambda,
                   "error_mode": error_mode, "iters": iters, "regen": regen,
                   "health_index": health_index, "random_level_probs": probs,
                   "matched_level_idx": matched_level, "landscapes": landscapes})
    out = Path(results_dir) / sweep
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{tag}.json"
    if path.exists():
        print(f"skip {tag}: already done")
        return json.loads(path.read_text())["summary"]

    image_id = os.environ.get("MODAL_IMAGE_ID")  # set by Modal inside every container
    print(f"{tag} on {jax.devices()} in image {image_id}")
    record, params = run_single(condition, seed, scarcity=scarcity, self_model=self_model,
                                coupling_lambda=coupling_lambda, iters=iters,
                                decay_iters=decay_iters, batch=batch, error_mode=error_mode,
                                regen=regen, health_index=health_index, random_level_probs=probs,
                                matched_level_idx=matched_level, landscapes=landscapes)
    record["summary"]["device"] = jax.devices()[0].device_kind
    record["summary"]["modal_image_id"] = image_id  # recorded from 2026-12-01; earlier runs lack it
    record["summary"]["jax_version"] = jax.__version__
    path.write_text(json.dumps(record))
    with open(out / f"{tag}_params.pkl", "wb") as f:
        pickle.dump(jax.device_get(params), f)
    commit()
    return record["summary"]


@app.function(image=image, gpu=GPU, timeout=TIMEOUT, volumes={RESULTS: volume})
def run_one(sweep: str, condition: str, seed: int, scarcity: float, self_model: bool,
            coupling_lambda: float, iters: int, decay_iters: int, batch: int,
            error_mode: str = "random", regen: bool = False, health_index: str = "habitat",
            random_probs: list = None, matched_level: int = 1, landscapes: str = "synthetic"):
    return run_one_impl(sweep, condition, seed, scarcity, self_model, coupling_lambda,
                        iters, decay_iters, batch, error_mode=error_mode, regen=regen,
                        health_index=health_index, random_probs=random_probs,
                        matched_level=matched_level, landscapes=landscapes, commit=volume.commit)


def collect_impl(results_dir: str, sweep: str) -> list:
    """Summaries of every run saved for this sweep."""
    folder = Path(results_dir) / sweep
    if not folder.exists():
        return []
    from ecovalues.experiment import decay_outcomes
    rows = []
    for f in sorted(folder.glob("*.json")):
        if f.name.startswith("summary"):
            continue
        record = json.loads(f.read_text())
        # Backfill fields added after older runs were saved.
        rows.append(decay_outcomes(record.get("decay", [])) | record["summary"])
    return rows


@app.function(image=image, volumes={RESULTS: volume})
def collect(sweep: str) -> list:
    # CPU-only container: keep JAX from probing for CUDA (harmless but noisy traceback).
    # Set here, not on the image, so GPU training runs still use the GPU.
    os.environ["JAX_PLATFORMS"] = "cpu"
    volume.reload()
    return collect_impl(RESULTS, sweep)


def diagnose_impl(results_dir: str, sweep: str, run_file: str) -> dict:
    """Reload a saved agent and record how it manages land at fixed compute (no training)."""
    import pickle
    from ecovalues import agent as A, env as E
    from ecovalues.evaluate import episode_metrics
    path = Path(results_dir) / sweep / run_file
    record = json.loads(path.read_text())
    s = record["summary"]
    with open(path.with_name(path.stem + "_params.pkl"), "rb") as f:
        params = pickle.load(f)
    cfg = A.AgentConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in record["config"].items()})
    preset = ("plains_real" if s.get("landscapes", "synthetic") == "real"
              else "plains_dynamic_regen" if s.get("regen", False) else "plains_dynamic")
    p = E.PRESETS[preset]._replace(graze_price=s.get("graze_price", 0.30),
                                   health_weights=E.HEALTH_INDICES[s.get("health_index", "habitat")])
    m = episode_metrics(params, cfg, p)
    keys = ("condition", "seed", "scarcity", "self_model", "coupling_lambda")
    return {k: s[k] for k in keys} | {"error_mode": s.get("error_mode", "random"),
                                      "iters": s.get("iters", 300),
                                      "regen": s.get("regen", False),
                                      "health_index": s.get("health_index", "habitat"),
                                      "random_level_probs": s.get("random_level_probs", [0.25] * 4),
                                      "matched_level_idx": s.get("matched_level_idx", 1),
                                      "landscapes": s.get("landscapes", "synthetic")} | {
        f"home_{k}": v for k, v in m.items() if k.startswith("mgmt_")}


@app.function(image=image, gpu=GPU, timeout=TIMEOUT, volumes={RESULTS: volume})
def diagnose_one(sweep: str, run_file: str) -> dict:
    return diagnose_impl(RESULTS, sweep, run_file)


@app.function(image=image, volumes={RESULTS: volume})
def list_runs(sweep: str) -> list:
    volume.reload()
    folder = Path(RESULTS) / sweep
    return sorted(f.name for f in folder.glob("*.json") if not f.name.startswith("summary"))


def _condition_label(r):
    """Same labelling as analyze.condition_label (duplicated so the local side needs no numpy)."""
    probs = tuple(float(x) for x in r.get("random_level_probs", (0.25, 0.25, 0.25, 0.25)))
    if r["condition"] == "random" and probs != (0.25, 0.25, 0.25, 0.25):
        return "random(p=" + "/".join(f"{x:g}" for x in probs) + ")"
    level = int(r.get("matched_level_idx", 1))
    if r["condition"] == "matched" and level != 1:
        return f"matched({(4, 8, 16, 32)[level]} sims)"
    return r["condition"]


def management_table(rows: list) -> str:
    """Mean share of land under each management, by setting and condition."""
    from collections import defaultdict
    names = ("rest", "graze_light", "graze_heavy", "crop", "regen_crop", "restore", "treat", "develop")
    groups = defaultdict(list)
    for r in rows:
        key = (r["scarcity"], r["self_model"], r["error_mode"], r.get("regen", False),
               r.get("health_index", "habitat"), r["iters"], r.get("landscapes", "synthetic"), _condition_label(r))
        groups[key].append(r)
    lines = ["| Scarcity | Self-model | Errors | Regen | Health index | Iterations | Landscapes | Condition | n | "
             + " | ".join(names) + " |", "| --- " * (9 + len(names)) + "|"]
    for key in sorted(groups):
        g = groups[key]
        means = [sum(r.get(f"home_mgmt_{n}", 0.0) for r in g) / len(g) for n in names]
        lines.append("| " + " | ".join(str(k) for k in key[:7]) + f" | {key[7]} | {len(g)} | "
                     + " | ".join(f"{m:.2f}" for m in means) + " |")
    return "\n".join(lines)


@app.function(image=image)
def make_report(rows: list) -> str:
    """Build the statistics report remotely, so the local machine needs only `modal`."""
    os.environ["JAX_PLATFORMS"] = "cpu"  # CPU-only container; see collect()
    from analyze import analyze
    return analyze(rows)


@app.local_entrypoint()
def main(sweep: str = "pilot", conditions: str = "coupled,never", seeds: int = 5,
         scarcities: str = "0.3,0.6,0.9", self_model: str = "both", coupling_lambda: float = 15.0,
         iters: int = 300, decay_iters: int = 50, batch: int = 256, error_mode: str = "random",
         regen: bool = False, health_index: str = "habitat", random_probs: str = "",
         matched_level: int = 1, landscapes: str = "synthetic",
         smoke: bool = False, report_only: bool = False, diagnose: bool = False):
    if diagnose:
        # Re-evaluate every saved agent in the sweep and tabulate its land management.
        files = list_runs.remote(sweep)
        print(f"Diagnosing {len(files)} saved agents in '{sweep}' (evaluation only, no training)")
        rows = [r for r in diagnose_one.starmap([(sweep, f) for f in files], return_exceptions=True)
                if not isinstance(r, Exception)]
        local = Path("results") / sweep
        local.mkdir(parents=True, exist_ok=True)
        (local / "management.json").write_text(json.dumps(rows, indent=1))
        table = management_table(rows)
        (local / "management.md").write_text(table)
        print(table)
        print(f"\n{len(rows)} of {len(files)} agents diagnosed. Saved {local / 'management.md'}.")
        return
    if report_only:
        # Rebuild summary.json and report.md from everything saved for this sweep; no new runs.
        local = Path("results") / sweep
        local.mkdir(parents=True, exist_ok=True)
        all_rows = collect.remote(sweep)
        (local / "summary.json").write_text(json.dumps(all_rows, indent=1))
        report = make_report.remote(all_rows)
        (local / "report.md").write_text(report)
        print(report)
        print(f"\nRebuilt {local / 'summary.json'} and report.md from {len(all_rows)} saved runs.")
        return
    if smoke:
        sweep, conditions, seeds, scarcities, self_model = "smoke", "coupled", 1, "0.6", "on"
        iters, decay_iters, batch = 5, 2, 32

    probs = None
    if random_probs:
        # Level probabilities for the random control, for 4/8/16/32 simulations, e.g. 0.45,0.35,0.15,0.05.
        probs = [float(x) for x in random_probs.split(",")]
        if len(probs) != 4 or abs(sum(probs) - 1.0) > 1e-6 or min(probs) < 0:
            raise SystemExit(f"--random-probs needs 4 non-negative values summing to 1, got {random_probs}")
        if "random" not in conditions.split(","):
            raise SystemExit("--random-probs only affects the random condition; add it to --conditions")
    if matched_level != 1:
        # Fixed compute level for the matched control: 0/1/2/3 = 4/8/16/32 simulations.
        if matched_level not in (0, 1, 2, 3):
            raise SystemExit(f"--matched-level must be 0, 1, 2 or 3 (4/8/16/32 sims), got {matched_level}")
        if "matched" not in conditions.split(","):
            raise SystemExit("--matched-level only affects the matched condition; add it to --conditions")
    if landscapes not in ("synthetic", "real"):
        raise SystemExit(f"--landscapes must be synthetic or real, got {landscapes}")
    if landscapes == "real":
        if not regen:
            raise SystemExit("--landscapes real needs --regen (the banks are built for environment v2)")
        missing = [b for b in ("plains_real", "rangeland_real")
                   if not (Path("results/real_landscapes") / f"{b}_bank.npz").exists()]
        if missing:
            raise SystemExit(f"missing landscape banks {missing}; run prepare_landscapes.py first")
    sm_values = {"both": [False, True], "on": [True], "off": [False]}[self_model]
    grid = [
        (sweep, cond, seed, float(sc), sm, coupling_lambda, iters, decay_iters, batch, error_mode, regen,
         health_index, probs if cond == "random" else None, matched_level if cond == "matched" else 1,
         landscapes)
        for cond, sc, sm, seed in itertools.product(
            conditions.split(","), scarcities.split(","), sm_values, range(seeds))
    ]
    random.Random(0).shuffle(grid)  # spread GPU types evenly across conditions
    print(f"Sweep '{sweep}': {len(grid)} runs on {GPU} "
          f"({iters} training + {decay_iters} decay iterations, batch {batch}, errors {error_mode}, "
          f"{'v2 with regenerative cropping' if regen else 'v1'}, {health_index} health index"
          + (f", random level probs {probs}" if probs else "")
          + (f", matched level {matched_level} ({(4, 8, 16, 32)[matched_level]} sims)" if matched_level != 1 else "")
          + (", real landscapes (plains_real / rangeland_real)" if landscapes == "real" else "")
          + ")")

    rows, failures = [], 0
    for result in run_one.starmap(grid, return_exceptions=True):
        if isinstance(result, Exception):
            failures += 1
            print(f"run failed: {result}")
            continue
        rows.append(result)
        print(f"done {result['condition']:>8} sc {result['scarcity']} sm {result['self_model']!s:5} "
              f"seed {result['seed']}: health {result['home_health']:.3f} "
              f"pref {result['home_pref']:.3f} ({result['seconds'] / 60:.1f} min) "
              f"image {result.get('modal_image_id')}")

    import datetime
    local = Path("results") / sweep
    local.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    (local / f"summary_{stamp}.json").write_text(json.dumps(rows, indent=1))  # this command only
    all_rows = collect.remote(sweep)  # every run in the sweep, including earlier commands
    (local / "summary.json").write_text(json.dumps(all_rows, indent=1))
    minutes = sum(r["seconds"] for r in rows) / 60
    print(f"\n{len(rows)} runs finished, {failures} failed. GPU time about {minutes:.0f} minutes "
          f"(about ${minutes / 60 * 0.80:.2f} at L4 rates, plus startup).")
    images = sorted({str(r.get("modal_image_id")) for r in rows})
    print(f"Modal image ID(s) for this command: {', '.join(images) if images else 'none'}")

    if all_rows and not smoke:
        report = make_report.remote(all_rows)
        (local / "report.md").write_text(report)
        print(report)
        print(f"\nThis command: {local / f'summary_{stamp}.json'} ({len(rows)} runs). "
              f"Whole sweep: {local / 'summary.json'} and report.md ({len(all_rows)} runs).")
