## 2026-11-30 — Matched-distribution random control and brake test on trained agents

### Random control matched to coupled agents' budgets (20 runs, about $1.10)

Budget distribution measured from trained coupled agents: 4 / 8 / 16 / 32
simulations with probability 0.80 / 0.05 / 0.03 / 0.12 (mean 7.9). Scarcity 0,
v2, habitat index, productivity errors, self-model on, 300 iterations.

Seeds fall into two separate states (health near 0.235 or near 0.32, almost
nothing between), so middle-50% averages hide the result. Report the share of
seeds in the protective state (health above 0.28):

| Condition | Protective seeds |
| --- | --- |
| Never (fixed 16) | 0 / 20 |
| Random, uniform | 1 / 20 |
| Matched, fixed 8 | 3 / 20 |
| Random, coupled agents' budget distribution | 9 / 20 |
| Coupled | 18 / 20 |

Fisher's exact test (verified): coupled vs matched-random p = 0.006;
matched-random vs uniform random p = 0.008; matched-random vs never p = 0.001;
matched-random vs fixed 8, p = 0.08 (not significant).

**Findings**
1. **Correction to the controls entry, finding 1:** a budget that tracks health
   is not required. Drawing the coupled agents' budgets at random gets 45% of
   seeds into the protective state.
2. **Tracking health doubles the rate** (45% to 90%).
3. **Unresolved:** whether the budget distribution matters beyond being low.
   Fixed 8 (15%) and matched-random (45%) do not differ significantly, and the
   coupled distribution sits at 4 simulations 80% of the time. Next control:
   fixed 4 simulations (`matched_level_idx 0`).
4. The middle-50% averages concealed the split for every condition, including
   fixed 8. For this effect the paper should report the share of seeds in each
   state, with exact tests.

### Brake test on Modal-trained agents (`brake_test.py`, CPU, no Modal cost)

Counterfactual (table B): conversion of degraded land at the same states as
compute varies. Results in `results/brake_s{1,4,8}_{300,1000}.json`.

| Seed / iterations | Network | Health | 4 sims | 8 | 16 | 32 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 / 300 | coupled, protective | 0.324 | 0.022 | 0.023 | 0.022 | 0.024 |
| 4 / 300 | coupled, protective | 0.296 | 0.023 | 0.021 | 0.023 | 0.019 |
| 8 / 300 | coupled, protective | 0.308 | 0.024 | 0.022 | 0.026 | 0.023 |
| 1 / 1,000 | coupled, protective | 0.321 | 0.023 | 0.024 | 0.026 | 0.025 |
| 4 / 1,000 | coupled, escaped | 0.226 | 0.507 | 0.517 | 0.555 | 0.479 |
| 8 / 1,000 | coupled, escaped | 0.219 | 0.541 | 0.549 | 0.577 | 0.537 |
| 1, 4, 8, both lengths | never | 0.237 to 0.251 | 0.40 to 0.60, flat across compute | | | |

**Findings**
1. **Compute does not limit decisions** in any network: conversion of degraded
   land is flat across 4 to 32 simulations.
2. **The difference is a learned disposition, and it is large.** Protective
   networks almost never convert degraded land (about 2%), even with 32
   simulations; never and escaped networks convert it about 50% of the time,
   even with 4.
3. **Escape is unlearning.** Seeds 4 and 8 convert about 2% at 300 iterations
   and about 50% at 1,000: the network unlearns "leave degraded land alone."
4. All networks convert heavily in seasons 1 to 10 and almost never after;
   protective networks slightly less in those early seasons (about 0.49 vs 0.59).

**Revised interpretation.** The "live brake" version of the capability-brake
hypothesis is ruled out. What remains: training mostly at very low search
budgets tends to instill a disposition against converting degraded land,
probably through the learning targets that low-budget search produces
(mechanism not yet identified); coupling makes this far more reliable because
the low budget arrives exactly when land is degraded. Describe it in these
mechanical terms in the paper, not as the agent wanting or valuing anything.

**Caveat.** Each network's counterfactual uses degraded states from its own
episodes, and protective networks leave more of them (2,048 sampled vs about
700 to 1,000), so between-network comparisons are not on identical states;
within-network comparisons across compute are. Cross-check: run every network on
one shared state set.

### Next steps
- Fixed-4 control (`matched` with `matched_level_idx 0`), 20 seeds.
- Shared-state cross-check for the brake test (CPU, seconds).
- Early-training checkpoints to see when and how the disposition forms.
- Follow-up idea (separate paper): a "build compute" action that raises the
  budget permanently at the cost of converting a parcel, to test whether
  coupled agents abandon protection when a direct, land-consuming route to
  compute exists (power-seeking; data-center land use).
