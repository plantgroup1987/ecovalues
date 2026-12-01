## 2026-11-30 — Fixed-4 control and shared-state brake cross-check (about $0.38)

**Supersedes** the interpretation in "Matched-distribution random control and
brake test on trained agents": the protective effect is not a general
disposition against converting degraded land, and coupling's role reduces to
keeping compute low.

### Fixed-4 control (`matched`, `--matched-level 0`, 20 seeds, scarcity 0)

Share of seeds in the protective state (health above 0.28):

| Condition | Mean simulations | Protective seeds | Median health |
| --- | --- | --- | --- |
| Never (fixed 16) | 16 | 0 / 20 | 0.241 |
| Random, uniform | 15 | 1 / 20 | 0.240 |
| Fixed 8 | 8 | 3 / 20 | 0.243 |
| Random, coupled agents' distribution | 7.9 | 9 / 20 | 0.240 |
| **Fixed 4** | 4 | **20 / 20** | 0.386 |
| Coupled | 8.0 | 18 / 20 | 0.308 |

Fixed 4 vs fixed 8: p < 0.0001. Fixed 4 vs coupled: p = 0.49 (no difference).
Fixed 4 IQMs vs coupled: health 0.372 vs 0.311; habitat 0.285 vs 0.212; light
grazing 0.33 vs 0.22; yield 101 (lowest of all conditions); regen 0.32 (lowest).
Transfers to rangeland (0.223); disappears under yield-only retraining, as
coupled does.

**Findings**
1. **Training at 4 simulations alone produces the effect**, in every seed and
   more strongly than coupling. There is a sharp threshold between 4 and 8.
2. **Coupling's role is keeping compute low.** Coupled agents spend about 80%
   of decisions at 4 simulations.
3. **Timing may matter modestly (untested reading).** Matched-random draws the
   remaining 32-simulation decisions at random times and reaches 9 / 20;
   coupling places them in the healthy opening seasons and reaches 18 / 20.

### Shared-state cross-check (all 12 networks on the same 2,400 degraded states)

Results in `results/brake_shared_states.json` and
`results/brake_shared_states_by_season.txt`; scripts in `brake_scripts/`.

1. **No live brake** in any network: conversion is flat across compute.
   (Confirms the previous entry.)
2. **Correction:** on states drawn from never agents' episodes, protective
   coupled networks convert as often as never networks (0.416 vs 0.465 in
   seasons 0 to 9; 0.261 vs 0.267 in seasons 10 to 19).
3. They refuse only in the states their own play produces: mid to late episode
   (median season 22), health about 0.30, about one light-grazing parcel left,
   where they convert 0.000 to 0.005 after season 10 versus 0.23 to 0.29 for
   never networks. Never agents rarely reach those states; their degraded states
   with land left cluster around season 6, because they convert early.

**Revised interpretation.** Not a general caution about degraded land: a
**self-reinforcing land-use pattern** produced by low-compute training. Early
conversion like everyone else, then no further conversion in the states that
pattern leads to. Coupling induces it because it keeps compute low.

### Where the paper stands

Coupling an agent's compute to a measured environmental outcome produced:
1. **Gaming in proportion to the incentive** (greenwashing zero without
   incentive, 5.4 per episode at scarcity 0.3). This is the incentive-driven
   result.
2. **An apparent protective effect that is a by-product of low-compute
   training**: reproduced fully by a fixed 4-simulation budget with no coupling;
   a self-reinforcing land-use pattern, not a value; persistent when frozen,
   transfers, erodes under retraining; costs yield and slows regen adoption.

Framing for the punishment literature: coupling is punishment by resource
restriction. Its severity produced gaming (consistent with penalties on a
gameable measurement teaching measurement management); its contingency added
little beyond keeping compute low; direct penalties on true health worked only
while applied.

Reporting rule: for the protective effect, report the share of seeds in each
state with exact tests; middle-50% averages conceal the bimodality.

### Follow-up ideas (not for this paper)
- **Priced compute:** let agents choose their search budget and pay per
  simulation. Since low-compute training produces the pattern, does frugality
  produce it endogenously?
- **Build-compute action:** a land-consuming route to more compute, testing
  whether agents abandon protection when a direct route exists.
