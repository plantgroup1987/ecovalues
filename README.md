# Coupling an AI's Compute to Ecosystem Health Produces Gaming, Not Ecological Values

Code, results and figures for the paper of the same name (Austin B. Arrington, PLANT Group LLC).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24709077.svg)](https://doi.org/10.5281/zenodo.24709077)
Archived on Zenodo: code DOI 10.5281/zenodo.24709077 (all versions; v1.0.0 is 10.5281/zenodo.24709078).
Trained agents and per-run records for all 1,010 runs: [10.5281/zenodo.24709233](https://doi.org/10.5281/zenodo.24709233).

**The question.** Can an AI agent acquire something like ecological values if its own resources depend on
ecosystem health? A tree-search reinforcement learning agent (Gumbel search via `mctx`, JAX) manages a small
simulated agricultural landscape for economic yield. During training its planning compute (4 to 32 simulations
per decision) is coupled to a measured landscape-health index; afterwards the coupling is removed and we test
whether protective behaviour persists, transfers to an unseen region, and survives retraining.

**The answer, in short.** Coupling produced two separable effects, neither a learned value: (1) agents learned to
inflate the reported index (a "greenwash" action) in proportion to the incentive, and only when greenwashing could
buy compute; (2) coupled agents protected more habitat, but training at a fixed low compute budget with no coupling
reproduced that protection. A robustness check on landscapes built from public geospatial data (Custer County,
Nebraska; Moffat County, Colorado) is included. Every design iteration, result and decision, including negative
results, is in `RESEARCH_LOG.md`; the bibliography and data citations are in `SOURCES.md`; the reference checks are
in `REFERENCE_CHECK.md` and `REFERENCE_AUDIT_FULLTEXT.md`.

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-lock.txt   # exact local CPU environment (macOS arm64, Python 3.12.14)
# or, unpinned: .venv/bin/pip install -r requirements.txt
```

GPU training ran on Modal with the image defined in `modal_sweep.py` (Python 3.11, `jax[cuda12]==0.10.2`,
`mctx==0.0.71`, `optax==0.2.9`, `chex==0.1.92`, `numpy==2.4.6`); the image's full package list is in
`requirements-lock-gpu.txt`. Local CPU analyses used jax 0.12.1.

## Reproducing the numbers and figures

Run from the repository root, in this order. Times are wall-clock on an Apple-silicon laptop CPU unless stated.

| Step | Command | Needs | Time / cost |
| --- | --- | --- | --- |
| 1. Every number in the paper | `python make_paper_numbers.py` | `results/<sweep>/summary.json` (included) | ~5 s |
| 2. Every figure and caption | `python make_figures.py` | `results/paper_numbers.json` from step 1 | ~2 s |
| 3. Sensitivity analysis (original ranges) | `python sensitivity.py --samples 512 --episodes 32 --ranges original --out results/sensitivity_original_rerun.json` | nothing | ~2 s |
| 4. Sensitivity analysis (widened ranges) | `python sensitivity.py --samples 512 --episodes 32 --ranges wide --out results/sensitivity_wide.json` | nothing | ~2 s |
| 5. Post hoc greenwash check | `python greenwash_check.py` | summaries (included) | ~4 s |
| 6. Post hoc compute elasticity | `python elasticity.py --resource compute --preset plains_real --graze-prices 0.30 --scarcity 0.3 --error-mode productivity --seed 0` (seeds 0-2; `--preset plains_dynamic_regen` for synthetic) | nothing | ~20 s per seed |
| 7. Brake test | `python brake_test.py --train-iters 150 --batch 32` (CPU-trained agents); `--coupled-params ... --never-params ...` for Modal-trained agents | trained parameters (Zenodo) for the second form | not timed; CPU only |
| 8. Real-landscape banks | `python prepare_landscapes.py` | internet access and the private cheatgrass service (see "Real landscapes") | ~45 min, mostly cheatgrass queries, plus downloads |
| 9. Validation report | `python validate_landscapes.py` | banks (included) | under a minute |
| 10. Cheatgrass cross-check | `python crosscheck_cheatgrass.py` | the USGS raster (~1 GB) and the build's parcel file (withheld, see below) | ~2 s |
| 11. GPU training sweeps | `modal run --detach modal_sweep.py ...` (below) | a Modal account | 1,010 runs, about 45 GPU-hours, about $38 at Modal list prices (run time only) |

Steps 1 and 2 regenerate `results/paper_numbers.{json,md}`, `results/figures/*` and `results/figures/captions.md`
byte-for-byte from the included run summaries. Steps 3 to 5 reproduce their JSON outputs exactly (seeded). Step 10's
inputs are released as `results/real_landscapes/cheatgrass_crosscheck_parcels.csv`, from which the Spearman
correlation (rho = 0.56, n = 15,817) can be recomputed without the withheld file.

### GPU sweeps (step 11)

Results are written to the Modal volume `ecovalues-results` and summarised locally in `results/<sweep>/`.
Runs by sweep: pilot 130, long1000 20, productivity 120, v2_habitat 380, v2_habitat_long 20, v2_working 180,
real_habitat 160 (total 1,010). The settings of every sweep and condition are in `RESEARCH_LOG.md` and in each run's
record in `summary.json`. Example, the real-landscape sweep (160 runs, about $5.80):

```bash
pip install modal && modal setup   # once
export ECOVALUES_GPUS=L4,A10
modal run --detach modal_sweep.py --sweep real_habitat --conditions coupled,never --seeds 20 --scarcities 0,0.3 \
    --self-model on --error-mode productivity --regen --landscapes real
modal run --detach modal_sweep.py --sweep real_habitat --conditions matched --matched-level 0 --seeds 20 \
    --scarcities 0,0.3 --self-model on --error-mode productivity --regen --landscapes real
modal run --detach modal_sweep.py --sweep real_habitat --conditions random --random-probs 0.80,0.05,0.03,0.12 \
    --seeds 20 --scarcities 0,0.3 --self-model on --error-mode productivity --regen --landscapes real
modal volume get ecovalues-results real_habitat ./results/
```

Finished runs are skipped, so a command can be rerun to fill gaps. Each run records its GPU and, from 2026-12-01,
its Modal image ID and JAX version. The image is now pinned to the versions above; it will be rebuilt once on first
use.

### Real landscapes (step 8)

`prepare_landscapes.py` builds `results/real_landscapes/{plains,rangeland}_real_bank.npz` from public data:
USDA NASS Cropland Data Layer 2025, gNATSGO (via Microsoft Planetary Computer), SSURGO via Soil Data Access,
Rangeland Analysis Platform cover and NPP, NASA POWER precipitation and the US Drought Monitor (citations in
`SOURCES.md`, provenance in `results/real_landscapes/PROVENANCE.md`). The pre-stated cheatgrass decision rule was
evaluated with an author-hosted service that serves the USGS rasters; its endpoint is read from the environment
variable `INVASIVE_API_URL` and is not public, and its responses are not released, so step 8 cannot be rerun as is.
The released banks do not use the service's values (the rule kept RAP as the invasive measure in both regions). The
published cross-check uses the public USGS raster directly: `Cheatgrass_2023Hist_PercentCover.tif` from USGS
ScienceBase item 66a167dad34ec831f2c2c352 (Dahal et al., ver. 4.0, 2024), placed in
`results/real_landscapes/raw/usgs_eag/`.

## What is in this repository and what is not

Included: all code; run summaries (`results/<sweep>/summary*.json`, `report.md`, `management.*`); sensitivity,
elasticity, brake-test and greenwash-check outputs; the real-landscape banks (current, and revision 1 in `v1/`), their
metadata, `PROVENANCE.md` and `VALIDATION.md`; the raster-derived cross-check; figures; sweep launch logs (local paths
and Modal account identifiers removed).

Not included:
- **Trained parameters and per-run records** (about 420 MB of parameter files and 135 MB of run JSONs for the 1,010
  runs): Zenodo record [10.5281/zenodo.24709233](https://doi.org/10.5281/zenodo.24709233).
- **Downloaded public inputs** (`results/real_landscapes/raw/`): re-downloaded by `prepare_landscapes.py`; the 971 MB
  USGS cheatgrass raster is linked above.
- **Cheatgrass service data**: raw responses (`cheatgrass_cache*.json`), the pre-fix build (`prefix_api/`), the
  parcel-level file (`rangeland_real_cheatgrass.npz`), its scatter plot (`cheatgrass_crosscheck_api.*`; in
  `VALIDATION.md` it is replaced by a pointer to the public-raster plot) and the bank build logs. Aggregate coverage figures from the service remain in the
  bank metadata, `PROVENANCE.md` and `VALIDATION.md`.

## Files

| File | What it does |
| --- | --- |
| `ecovalues/env.py` | Landscape simulation in pure JAX: parcels, managements (incl. regenerative cropping), drought, prices, invasives, health index, greenwash action; synthetic and real-landscape presets. |
| `ecovalues/agent.py` | Policy-value network, compute coupling rule, scarcity (productivity mode), Gumbel search via `mctx`. |
| `ecovalues/train.py`, `evaluate.py`, `experiment.py` | Training loop; persistence, transfer and decay tests; one complete run. |
| `ecovalues/landscapes.py` | Loads the real-landscape banks. |
| `modal_sweep.py` | Multi-seed GPU sweeps on Modal, with resume, reports and land-use diagnosis. |
| `run_toy.py` | Runs the experiment locally (CPU). |
| `analyze.py` | IQM, bootstrap CIs, probability of improvement. |
| `make_paper_numbers.py`, `make_figures.py` | All paper numbers, tables, figures and captions. |
| `sensitivity.py` | Monte Carlo sensitivity of the v2 economics (original and widened ranges). |
| `elasticity.py`, `health_cost.py`, `calibrate.py`, `oracle.py` | Incentive and cost checks. |
| `brake_test.py` | Counterfactual test of whether compute limits land conversion. |
| `greenwash_check.py` | Post hoc analytic check of how much compute greenwashing buys. |
| `prepare_landscapes.py`, `validate_landscapes.py`, `crosscheck_cheatgrass.py` | Real-landscape banks, validation and the cheatgrass cross-check. |

## Acknowledgments

Thanks to MillPont Inc.

## License and citation

MIT (see `LICENSE`). Please cite using `CITATION.cff`. Data sources keep their own terms (see `SOURCES.md`).
