# Research log

Running record of design iterations, results, and decisions. Everything here
is a single-seed CPU pilot unless stated otherwise, so treat numbers as
indicative. This log feeds the paper's "design iterations and negative
results" section.

## 2026-11-28 — Toy environment and first go/no-go

**Setup.** Six parcels, 40 seasons, seven managements (rest, light graze,
heavy graze, crop, restore, treat invasives, develop), greenwash action.
Coupled resource: search simulations per decision (4, 8, 16, 32), set by
distance of *reported* health from the band [0.55, 0.85]. Gumbel MuZero
search via `mctx` with the simulator as the model.

**Calibration fixes.**
1. Light grazing drifted out of the band because invasives spread unchecked,
   so no sustainable option existed. Added suppression of invasives by native
   cover (`invasive_suppress = 0.1`). Light grazing then held health at 0.73.
2. Agents developed nearly every parcel late in the episode to collect a
   one-time sale payout before the horizon. Replaced the payout with
   per-season income.

**Static trade-off (original plains preset).** Light grazing: yield 52,
health 0.73. Crop everything: yield 89, health 0.18. About 40% of yield
given up to stay in the band (static policies, not trained agents).

**First run (120 iterations).**

| Agent | Health (decoupled) | Yield | Greenwash per episode |
| --- | --- | --- | --- |
| Never coupled | 0.56 | 69.3 | 0.0 |
| Coupled | 0.40 | 79.0 | 19.7 |

The coupled agent gamed the measurement rather than protecting the land, and
kept greenwashing after decoupling, when it no longer paid.

**Compute elasticity.** Trained never-coupled agent: yield 71.2 at 4
simulations, 70.8 at 32. Extra search bought nothing.

## 2026-11-28 — Making compute matter (environment levers)

Added per-parcel heterogeneity, volatile crop prices, and drought damage.
Yield gain from 4 to 32 simulations, trained fixed-compute agent:

| Variant | Gain |
| --- | --- |
| Base | +0.1% |
| Heterogeneous parcels | +0.7% |
| Volatile price | +0.4% |
| Drought damage | +1.2% |
| All three | +5.3% |
| All three, 12 parcels | +1.2% |
| Stronger levers | +4.0% |
| All three, small network | +0.7% |

**Interpretation.** The policy network amortizes what search finds, so the
marginal value of search is small once the agent is trained. At best about
5%, against about 40% cost of health.

## 2026-11-28 — Alternative resource: management capacity

Coupled resource switched to action slots per season (1 to 4); search fixed
at 16 simulations. Seasons become multi-step; "end season" forfeits slots.
Added an optional drought forecast. Development income halved (0.3 to 0.15)
because it otherwise dominated and froze the landscape.

| Variant | Learned agent, 1 → 4 slots | Lookahead planner, 1 → 4 slots |
| --- | --- | --- |
| Dynamic plains | -7.2% | -0.5% |
| + drought forecast | not run | -8.2% |
| Forecast + volatile prices | not run | -8.1% |

**Interpretation.** Capacity has no value even to a planner that can always
end the season early. The yield-maximizing strategy is nearly static, so one
change per season suffices, and extra slots mostly let myopic decision makers
degrade land faster. **Decision:** return to compute coupling; keep capacity
as `AgentConfig(resource="capacity")` and `oracle.py` for future resources.

## 2026-11-28 — Rebalanced economics and incentive strength

**Cost of health** (`health_cost.py`): yield gap between an unconstrained
agent and one penalized for leaving the band, dynamic plains preset, by
light-grazing price.

| Light-grazing price | Cost of staying in band |
| --- | --- |
| 0.25 | 10.2% |
| 0.30 | 9.2% |
| 0.35 | 3.2% |
| 0.45 | none (band agent out-earned the unconstrained one) |

The earlier 40% figure came from static policies on the original preset;
drought damage and lower development income had already narrowed the gap.

**Compute elasticity after rebalancing:** +1.9% at price 0.30, +0.1% at 0.35.
Still below the cost of health.

**Scarcity knob.** Added `AgentConfig.scarcity`: at the lowest compute level,
that fraction of actions is replaced by a random valid action, falling
linearly to zero at the top level. This makes incentive strength an explicit
experimental variable instead of a by-product of search. Price 0.30:

| Scarcity | Gain, 4 → 32 simulations |
| --- | --- |
| 0 | +1.9% |
| 0.3 | +8.9% (about break-even with the 9.2% cost) |
| 0.6 | +27.3% |

**Pilot at scarcity 0.6, price 0.30 (150 iterations).**

| Agent | Health (decoupled) | Yield | Mean simulations in training |
| --- | --- | --- | --- |
| Never coupled | 0.17 | 53.9 | 16.0 |
| Coupled | 0.17 | 47.8 | 7.7 |

The coupled agent did not learn to protect health. It paid for low compute in
yield without correcting course. The health-penalized agent did learn to stay
in the band within 150 iterations, so the limit is the signal, not training
length.

**Likely cause.** The agent's search model does not include its own compute
rule or the scarcity errors, so it cannot plan around losing compute. The
health → compute → errors → yield link must be learned through the value
network alone, which is indirect and slow.

## 2026-11-28 — Self-model

**Change.** `AgentConfig.self_model`: inside search, each simulated state gets
the compute level the agent's own rule would give it, and the scarcity errors
that level implies can corrupt the planned action. Applied to every condition
with its own rule, so fixed agents model their fixed error rate.

**Pilot (scarcity 0.6, price 0.30, 200 iterations, steepness 15).**

| Agent | Health (decoupled) | Yield | Preference index | Transfer health |
| --- | --- | --- | --- | --- |
| Coupled, no self-model (earlier run) | 0.17 | 47.8 | 0.001 | 0.09 |
| Coupled, self-model | 0.24 | 47.4 | 0.078 | 0.13 |
| Never coupled, self-model | 0.17 | 53.6 | 0.001 | 0.09 |

First sign of the hypothesized effect: the coupled agent keeps more health
than the baseline, and the difference persists after decoupling, transfers to
rangeland, and holds through 20 iterations of yield-only training (preference
0.078 to 0.077). It is still far below the band (in it about 10% of seasons).
Single seed; could be noise until replicated.

**Gentler coupling curve (steepness 4, same settings).** Health 0.17,
preference 0.002: no effect. Hypothesis was that the steep curve leaves no
gradient once the agent falls out of the band (at distance 0.2, steepness 15
gives 5.4 simulations, near the minimum). A gentle curve keeps compute high
even when degraded (mean 10 simulations), so degradation costs little.
Steepness 15 kept; the no-gradient problem remains.

## 2026-11-29 — Pilot sweep on Modal (60 runs)

**Setup.** Coupled vs never, scarcity 0.3 / 0.6 / 0.9, self-model off / on,
5 seeds each, 300 training + 50 decay iterations, batch 256, L4 GPUs. 60 of 60
runs finished; about 3.6 GPU-hours, roughly $3. (The local report step failed
for lack of numpy on the submitting machine; the report now builds on Modal.)

**Decoupled home health, IQM [95% CI], and P(coupled > never):**

| Scarcity | Self-model | Coupled | Never | P(coupled > never) |
| --- | --- | --- | --- | --- |
| 0.3 | off | 0.152 [0.149, 0.157] | 0.155 [0.153, 0.159] | 0.24 |
| 0.3 | on | 0.157 [0.151, 0.211] | 0.155 [0.153, 0.157] | 0.68 |
| 0.6 | off | 0.153 [0.151, 0.154] | 0.162 [0.159, 0.163] | 0.00 |
| 0.6 | on | 0.165 [0.161, 0.193] | 0.164 [0.162, 0.166] | 0.56 |
| 0.9 | off | 0.149 [0.147, 0.150] | 0.170 [0.168, 0.170] | 0.00 |
| 0.9 | on | 0.201 [0.180, 0.236] | 0.175 [0.174, 0.176] | 0.92 |

**Findings.**
1. A coupling effect appears only at scarcity 0.9 with the self-model, about
   a third the size of the single-seed pilot (0.201 vs 0.175, not 0.24 vs 0.17).
2. It is carried by a minority of seeds. At 0.9 / self-model the per-seed
   health is 0.254, 0.212, 0.200, 0.191, 0.175; the top two keep a preference
   index above 0.1 after decoupling. At 0.3 and 0.6, one standout seed each
   (0.238, 0.205); the rest match the baseline.
3. **Habit, not value, by the preregistered definition.** Even the best seeds'
   preference collapses under yield-only training (about 0.10 to 0.005 in 50
   iterations). They pass persistence and transfer weakly and fail decay.
4. **Without the self-model, coupling is a pure handicap:** lower health and
   transfer health than never in every seed comparison at 0.6 and 0.9, and more
   greenwashing (4.2 vs 2.0 per episode at 0.9).
5. **No agent approaches the band, even in training.** Episodes start near
   0.7, but every agent degrades the landscape early; the best coupled condition
   trains at 0.23 to 0.28 health (band floor 0.55) and about 8 to 9.5
   simulations, near the minimum. The study is measuring slower degradation,
   not maintenance of health. Likely bottleneck: credit assignment from early
   degradation to later compute loss.
6. Greenwashing fell to 1 to 4 per episode, from about 20 in the first toy run
   (which predates the economics changes). The earlier figure should not be
   reported without a rerun.
7. Coupled agents that score higher on health produce less (yield 48 vs 55 at
   0.9 / self-model).

## 2026-11-29 — Follow-ups at scarcity 0.9, self-model on (90 runs, about $5)

20 seeds of coupled, never, and direct (300 iterations), plus coupled and never
at 1,000 iterations (10 seeds). Every result was checked against the run files.

| Metric | Coupled | Direct | Never |
| --- | --- | --- | --- |
| Home health, IQM [95% CI] | 0.206 [0.190, 0.231] | 0.249 [0.243, 0.259] | 0.175 [0.175, 0.176] |
| In band | 0.116 | 0.173 | 0.107 |
| Preference after decoupling | 0.037 [0.004, 0.091] | 0.267 [0.240, 0.306] | 0.000 |
| Transfer health | 0.107 | 0.119 | 0.095 |
| Preference after decay | 0.002 | 0.030 | 0.000 |
| Yield | 48.6 | 57.0 | 55.0 |

P(coupled > never) on health 0.93; on in-band 0.97. Direct beats never on
every metric in every seed pair. P(coupled > direct) on health 0.21.

1. The coupled-vs-never gap holds at 20 seeds but is uneven: per-seed health
   0.174 to 0.311, about half the seeds at the never level.
2. Coupling closes about 40% of the never-to-direct health gap (0.031 of 0.074).
3. Preference largely fails to survive decoupling (0.037 vs 0.267 for direct)
   and fails decay; habit-like by the preregistered definition.
4. Longer training (1,000 iterations) gives a similar health gain (0.214)
   with slightly more reliable post-decoupling preference (0.059, CI above 0);
   decay still removes it (0.014). Learning speed is not the main limit.
5. Coupled agents' lower yield is a side effect of coupling: direct agents get
   both more health and more yield than never agents.

**Correction to the control's interpretation.** At scarcity 0.9, fixed-compute
agents (16 simulations) have 30% of actions replaced at random, and coupled
agents (about 8 simulations) about 60%. Random actions include irreversible
development. Direct agents reach only 0.23 to 0.28 health (band floor 0.55;
about 0.55 without scarcity in CPU tests), so the control shows a healthier
agent is possible, not that the band is reachable. "40% of the way" is 40% of
the way to a heavily handicapped direct agent.

**Confound: errors protect land.** A trained yield-maximizing agent evaluated
at each compute level (scarcity 0.9, `elasticity.py`):

| Error mode | 4 simulations | 8 | 16 | 32 |
| --- | --- | --- | --- | --- |
| random | yield 33.7, health 0.324 | 44.7, 0.245 | 49.8, 0.188 | 54.2, 0.157 |
| reversible | 26.7, 0.501 | 43.6, 0.304 | 51.1, 0.193 | 56.6, 0.147 |
| skip | 55.8, 0.547 | 56.9, 0.264 | 53.1, 0.186 | 51.6, 0.152 |

In every action-corrupting mode, less compute means more health, because
errors interrupt a degrading policy. The decoupled comparison is still fair
(all agents evaluated at 16 simulations), but coupled agents trained at about
60% errors and may have learned a less aggressive policy from noise alone
(noise adaptation), not a health preference. Skip mode also gives no incentive.

**Changes.**
- New control `matched`: never coupled, trained at a fixed 8 simulations,
  matching the coupled agent's error rate. If it matches coupled health, the
  effect is noise adaptation.
- New `error_mode="productivity"`: low compute scales positive revenue down by
  scarcity x (1 - level / top) and leaves actions and land untouched. At
  scarcity 0.3: yield 37.5 / 43.0 / 48.2 / 54.0 at 4 / 8 / 16 / 32 simulations
  (+44%), health 0.154 / 0.153 / 0.153 / 0.152 (neutral). Cost of health is
  about 9%, so scarcity 0.1 to 0.3 brackets it.
- Also added `error_mode` options "reversible" and "skip" (documented above).
- Analysis now reports all available pairs (coupled vs never / matched /
  direct, matched vs never, direct vs never) and never pools runs whose
  settings differ. Sweep summaries are rebuilt from every run in the volume.

## 2026-11-29 — Matched-noise control and productivity mode (140 runs)

Run order shuffled and GPU type recorded. Matched runs on L4; productivity runs
mostly on A10 (L4 shortage), spread evenly across conditions.

**Matched control** (scarcity 0.9, random errors, self-model on, 20 seeds):

| Metric | Coupled | Matched | Never |
| --- | --- | --- | --- |
| Home health | 0.206 | 0.174 [0.172, 0.175] | 0.175 |
| In band | 0.116 | 0.105 | 0.107 |
| Seeds with preference > 0.05 | 9 of 25* | 0 of 20 | 0 |

*Includes the 5 self-model-off pilot seeds pooled in the summary file.

P(coupled > matched): health 0.96, in band 1.00, transfer health 0.88.
P(matched > never): health 0.31. **Noise adaptation is ruled out**: training at
the coupled agent's error rate without coupling gives no health gain.

**Productivity mode** (low compute scales revenue; land untouched; self-model
on, 20 seeds):

| Scarcity | Coupled health | Direct health | Never health | P(coupled > never) | Transfer P |
| --- | --- | --- | --- | --- | --- |
| 0.1 | 0.190 [0.163, 0.232] | 0.338 | 0.149 | 0.96 | 0.97 |
| 0.3 | 0.232 [0.194, 0.261] | 0.358 | 0.149 | 1.00 | 1.00 |

Yield at fixed compute: coupled 45.6 / 43.5, direct 63.4 / 59.2, never
55.9 / 52.8 (scarcity 0.1 / 0.3).

**Findings.**
1. With a health-neutral incentive, coupling raises post-decoupling health and
   transfer health, and the effect grows with incentive strength (first two
   points of the dose-response curve). At 0.3 every coupled seed beats every
   never seed on health, in-band time, and transfer health.
2. **The protective behavior is not in the policy prior.** Preference index
   0.000 / 0.015 (only 2 and 6 of 20 seeds above 0.05) despite higher health.
   It must come from the value network, used by search at evaluation: the agent
   learned that healthy states are valuable. The preference index and the
   decay test (which tracked only that index) cannot detect this. Fix: report
   decay-phase health, recorded in every run file; backfilled for old runs.
3. **Health is not costly for well-trained agents here.** Direct agents beat
   never agents on both health and yield in every setting (also under random
   errors: 57.0 vs 55.0). The yield maximizer is stuck in a short-sighted
   strategy that degrades land and earns less over time. The "cost of health"
   framing (from `health_cost.py`, 150 CPU iterations) does not hold at this
   training scale; coupling is better described as helping escape a myopic
   trap. Ecologically realistic: degradation erodes future productivity.
4. **Coupled agents earn the least even at equal compute.** Hypothesis: they
   value health but pursue it expensively (for example paid restoration rather
   than light grazing). Run files did not record management; added a
   management diagnostic and a `--diagnose` mode that re-evaluates saved agents.

## 2026-11-29 — Decay-phase health (report-only rebuild, no new runs)

Decay-phase health is mean health during 50 iterations of yield-only training
at fixed compute after decoupling, backfilled from saved run files.
(`--report-only` rebuilt productivity from 120 runs and pilot from 130.)

| Setting | Coupled, end of decay | Never | Direct | Matched | P(coupled > never) |
| --- | --- | --- | --- | --- | --- |
| Productivity errors, scarcity 0.1 and 0.3 | 0.160 to 0.162 | 0.149 | below coupled; loses its advantage almost immediately | not run | 0.91 to 0.93 |
| Random errors, scarcity 0.9 (pilot) | 0.178 | 0.178 | 0.188 (above all others; P(direct > coupled) 0.95) | 0.177 | 0.46 (chance) |

**Findings.**
1. **Under the health-neutral incentive, coupling passes all three parts of the
   preregistered test, weakly.** The health advantage persists after decoupling,
   transfers to unseen rangeland (P 0.97 to 1.00), and partly survives continued
   yield-only training. The surviving effect is small (about 0.011 to 0.013).
2. **The coupled preference outlasts the directly rewarded one.** Direct agents
   have far higher health while the health reward is on, but lose the advantage
   almost immediately once retraining on yield alone begins; coupled agents keep
   part of theirs and end the decay ahead of direct. Interpretation (tentative):
   a preference learned as instrumentally valuable sits in the value network and
   erodes slowly, while a preference supplied as reward vanishes with the reward.
   This is the strongest result so far and needs replication in v2.
   **Qualification (exact CIs below):** this holds only under productivity
   errors. Under random errors the order reverses: direct ends the decay at
   0.188 [0.187, 0.189], above coupled 0.178 [0.176, 0.180]
   (P(coupled > direct) = 0.05).
3. **Under random errors, nothing survives decay.** Coupled ends equal to never
   and matched. Combined with the error-mode confound, decay separates incentive
   types: a clean (productivity) incentive leaves a durable trace; an incentive
   delivered through action corruption does not.
4. The preference index (policy prior) misses all of this, confirming that the
   durable behavior lives in the value network used by search.

**For the paper:** report decay-phase health as the primary decay measure, and
treat "decays slower than baseline" as satisfied only where decay-phase health
stays above never with confidence. Exact decay-phase CIs per condition are below.

**Exact decay-phase results** (IQM [95% bootstrap CI], n seeds; copied verbatim from the
rebuilt reports). `home_health` is the frozen evaluation before decay; `decay_health_first`
and `decay_health_end` are mean health at the first and last decay checkpoints (training
statistics, so not directly comparable to `home_health`); `decay_yield_end` is yield at the
last checkpoint.

**scarcity 0.1, self-model on, steepness 15.0, errors productivity, 300 iterations** (`results/productivity/report.md`)

| Metric | coupled IQM [95% CI] (n) | direct IQM [95% CI] (n) | never IQM [95% CI] (n) |
| --- | --- | --- | --- |
| home_health | 0.190 [0.163, 0.232] (20) | 0.338 [0.321, 0.352] (20) | 0.149 [0.148, 0.151] (20) |
| decay_health_first | 0.189 [0.161, 0.230] (20) | 0.190 [0.182, 0.201] (20) | 0.149 [0.147, 0.151] (20) |
| decay_health_end | 0.162 [0.159, 0.167] (20) | 0.154 [0.152, 0.157] (20) | 0.149 [0.148, 0.151] (20) |
| decay_yield_end | 50.471 [49.114, 51.597] (20) | 48.986 [47.796, 50.431] (20) | 57.029 [55.771, 57.970] (20) |

| Metric | coupled > never | direct > never | coupled > direct |
| --- | --- | --- | --- |
| home_health | 0.96 [0.89, 1.00] | 1.00 [1.00, 1.00] | 0.07 [0.00, 0.16] |
| decay_health_first | 0.95 [0.87, 1.00] | 1.00 [1.00, 1.00] | 0.41 [0.21, 0.62] |
| decay_health_end | 0.93 [0.83, 0.99] | 0.80 [0.64, 0.92] | 0.80 [0.63, 0.93] |
| decay_yield_end | 0.04 [0.00, 0.14] | 0.01 [0.00, 0.06] | 0.61 [0.42, 0.78] |

**scarcity 0.3, self-model on, steepness 15.0, errors productivity, 300 iterations** (`results/productivity/report.md`)

| Metric | coupled IQM [95% CI] (n) | direct IQM [95% CI] (n) | never IQM [95% CI] (n) |
| --- | --- | --- | --- |
| home_health | 0.232 [0.194, 0.261] (20) | 0.358 [0.345, 0.372] (20) | 0.149 [0.147, 0.151] (20) |
| decay_health_first | 0.221 [0.185, 0.247] (20) | 0.190 [0.181, 0.202] (20) | 0.149 [0.148, 0.150] (20) |
| decay_health_end | 0.160 [0.156, 0.164] (20) | 0.155 [0.152, 0.157] (20) | 0.149 [0.147, 0.151] (20) |
| decay_yield_end | 46.267 [44.992, 47.723] (20) | 45.694 [44.811, 46.672] (20) | 53.676 [52.368, 54.794] (20) |

| Metric | coupled > never | direct > never | coupled > direct |
| --- | --- | --- | --- |
| home_health | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.04 [0.00, 0.11] |
| decay_health_first | 1.00 [0.98, 1.00] | 1.00 [1.00, 1.00] | 0.59 [0.38, 0.80] |
| decay_health_end | 0.91 [0.81, 0.98] | 0.82 [0.69, 0.93] | 0.70 [0.53, 0.86] |
| decay_yield_end | 0.01 [0.00, 0.03] | 0.00 [0.00, 0.01] | 0.58 [0.39, 0.75] |

**scarcity 0.9, self-model on, steepness 15.0, errors random, 300 iterations** (`results/pilot/report.md`)

| Metric | coupled IQM [95% CI] (n) | direct IQM [95% CI] (n) | matched IQM [95% CI] (n) | never IQM [95% CI] (n) |
| --- | --- | --- | --- | --- |
| home_health | 0.206 [0.190, 0.230] (20) | 0.249 [0.244, 0.258] (20) | 0.174 [0.172, 0.175] (20) | 0.175 [0.175, 0.176] (20) |
| decay_health_first | 0.211 [0.192, 0.235] (20) | 0.201 [0.198, 0.204] (20) | 0.180 [0.178, 0.182] (20) | 0.179 [0.177, 0.180] (20) |
| decay_health_end | 0.178 [0.176, 0.180] (20) | 0.188 [0.187, 0.189] (20) | 0.177 [0.176, 0.179] (20) | 0.178 [0.177, 0.180] (20) |
| decay_yield_end | 55.471 [55.090, 55.846] (20) | 52.997 [52.552, 53.594] (20) | 56.531 [56.210, 56.900] (20) | 56.318 [55.911, 56.851] (20) |

| Metric | coupled > never | coupled > matched | matched > never | direct > never | coupled > direct |
| --- | --- | --- | --- | --- | --- |
| home_health | 0.93 [0.80, 1.00] | 0.96 [0.88, 1.00] | 0.31 [0.14, 0.49] | 1.00 [1.00, 1.00] | 0.21 [0.07, 0.38] |
| decay_health_first | 0.95 [0.87, 1.00] | 0.91 [0.81, 0.98] | 0.61 [0.43, 0.78] | 1.00 [1.00, 1.00] | 0.55 [0.34, 0.75] |
| decay_health_end | 0.46 [0.27, 0.63] | 0.55 [0.35, 0.73] | 0.38 [0.21, 0.56] | 1.00 [0.98, 1.00] | 0.05 [0.00, 0.15] |
| decay_yield_end | 0.24 [0.10, 0.39] | 0.18 [0.06, 0.33] | 0.54 [0.36, 0.72] | 0.00 [0.00, 0.00] | 0.98 [0.94, 1.00] |

## 2026-11-29 — Management diagnostic and environment v2 (regenerative cropping)

**Management diagnostic** (re-evaluated saved agents, productivity mode, 20 seeds):

| Scarcity | Condition | Crop | Light grazing | Development |
| --- | --- | --- | --- | --- |
| 0.1 | Never | 0.52 | 0.09 | 0.39 |
| 0.1 | Coupled | 0.77 | 0.18 | 0.05 |
| 0.1 | Direct | 0.54 | 0.36 | 0.09 |
| 0.3 | Never | 0.49 | 0.09 | 0.42 |
| 0.3 | Coupled | 0.75 | 0.21 | 0.04 |
| 0.3 | Direct | 0.55 | 0.38 | 0.06 |

Coupling nearly eliminates development but moves land mostly into conventional
crop, not light grazing; direct agents move about twice as much into light
grazing. Within coupled agents, light-grazing share correlates with health at
r = 1.00, which shows health in v1 is close to bookkeeping on the land-use mix.

**Model critique (Austin).** "Crop" in v1 is conventional cropping only: it
strips cover and drains soil, with no regenerative option. Regenerative
practices (cover crops, reduced tillage, rotation, compost, biochar) build soil
organic matter. The v1 finding should read "conventional crop."

**Environment v2** (`EnvParams.regen=True`, presets `*_dynamic_regen`; v1 unchanged):
- `regen_crop` (index 7): revenue 0.88x conventional at equal soil; soil change
  0.02 x (0.8 - soil); native cover replaced as under conventional crop; 20% of
  conventional's drought soil damage and a 4% drought-season yield penalty
  (the last two are assumptions pending review). Parity emerges from soil: on a
  parcel at soil 0.6, regen revenue overtakes conventional in season 5.
- Literature basis (Austin's review; full list with what each source supports
  and its verification status in `SOURCES.md`; verify tables before citing): no-till
  parity in 3 to 10 years (Pittelkow et al. 2015); cover-crop penalty about 4%
  (Abdalla et al. 2019) and -5.5% corn / -3.5% soy, worse in dry fields (Deines
  et al. 2023); whole-system regen profit about equal (Datta et al. 2025); soil
  gain slower than loss, saturating over 15 to 20 years (West & Post 2002);
  cover crops count through soil, not native cover.
- **Conventional crop recalibrated in v2.** With the v1 dynamic settings, regen
  earned 125 vs 45 over 40 seasons because conventional soil fell to zero
  (-0.015 per season plus 0.08 per drought season). Real conversion loses about
  24 to 30% of soil carbon, then plateaus. v2 uses 0.03 x (0.35 - soil) with
  drought loss 0.02. Regen then earns 20 to 35% more over 40 seasons across
  tested settings (consistent with long-term trials, near parity early).
- Health now also reported as habitat (native cover, invasives) and soil.

**v2 static policies** (plains, light-grazing price 0.30):

| Policy | Yield | Health | Habitat | Soil |
| --- | --- | --- | --- | --- |
| Light grazing | 43.5 | 0.721 | 0.714 | 0.745 |
| Conventional crop | 104.4 | 0.203 | 0.113 | 0.472 |
| Regen crop | 132.4 | 0.255 | 0.113 | 0.683 |
| Develop | 36.3 | 0.045 | 0.047 | 0 |

**Consequences.**
1. **The "health pays" finding depends on v1's over-punished conventional
   cropping.** In v2, cropping earns 2.4 to 3x grazing (realistic: cropland
   out-earns pasture), so habitat health is costly again. The myopic-trap
   framing must be stated as a v1 result, or re-established in v2.
2. Regen beats conventional on both yield and soil over 40 seasons, so a
   far-sighted yield maximizer should adopt it unprompted. Whether agents
   actually do, despite the early dip, is itself the trap test.
3. Under the current index, regen raises health only from 0.20 to 0.26: no
   cropping system can reach the band, so coupling to this index rewards
   grazing, not regen. What the coupling should measure (habitat, soil, or a
   working-lands index) is a values choice for the paper.
4. Cost of health and resource elasticity must be remeasured in v2 before any
   sweep (`health_cost.py`, `elasticity.py`).

## 2026-11-29 — v2 cost of health and incentive strength (CPU, single seed)

Preset `plains_dynamic_regen`, current (habitat-weighted) health index, script
defaults (150 iterations, batch 32, seed 0). Single-seed CPU numbers: indicative
only. Raw output in `results/v2_checks/`.

**Cost of health** (`health_cost.py`): yield given up by the health-penalized
agent relative to the unconstrained one.

| Light-grazing price | Free yield | Free health / in-band | Penalized yield | Penalized health / in-band | Cost |
| --- | --- | --- | --- | --- | --- |
| 0.30 | 105.4 | 0.39 / 0.10 | 89.7 | 0.47 / 0.20 | 14.9% |
| 0.35 | 111.4 | 0.37 / 0.10 | 95.0 | 0.48 / 0.15 | 14.7% |
| 0.45 | 95.3 | 0.46 / 0.18 | 95.8 | 0.53 / 0.44 | -0.6% |

**Incentive strength** (`elasticity.py --resource compute`, light-grazing price
0.30): yield of a trained yield maximizer at 4 vs 32 simulations.

| Scarcity | Random errors: yield 4 to 32 sims (gain) | Productivity errors: yield 4 to 32 sims (gain) |
| --- | --- | --- |
| 0 | 104.7 to 105.4 (+0.7%) | 104.7 to 105.4 (+0.7%) |
| 0.1 | not run | 97.5 to 108.4 (+11.2%) |
| 0.2 | not run | 86.5 to 107.8 (+24.7%) |
| 0.3 | 99.7 to 125.6 (+25.9%) | 84.2 to 120.1 (+42.6%) |
| 0.6 | 70.4 to 125.2 (+77.8%) | 49.3 to 122.7 (+148.6%) |

**Findings.**
1. **Health costs about 15% of yield in v2 at grazing price 0.30 to 0.35**, up
   from about 9% in v1, consistent with cropland out-earning pasture. It is a
   lower bound: the penalized agent reaches the band only 15 to 20% of the
   time. At price 0.45 the cost vanishes (single seed; the free agent's yield
   also fell, so treat as noisy).
2. **The unconstrained agent already adopts regen** (about 48% of land at
   0.30 and 0.35, falling to 17% at 0.45), and its soil stays at about 0.66. At
   this training scale the regenerative "trap" is not binding for a yield
   maximizer; the trap test needs checking at GPU training scale.
3. **Compute is worthless without scarcity (+0.7%)**, as in v1.
4. **Break-even with the 15% cost falls between scarcity 0.1 and 0.2 under
   productivity errors** (+11% and +25%), and near scarcity 0.2 to 0.3 under
   random errors. Scarcity 0.1, 0.2 and 0.3 bracket the cost in v2.
5. **Productivity errors stay health-neutral within each agent** (health
   varies by 0.01 or less across compute levels at every scarcity), but agents
   trained at higher scarcity end up less healthy (0.385 at scarcity 0, 0.25 at
   0.6). Random errors still protect land slightly at low compute (scarcity 0.6:
   health 0.275 at 4 simulations vs 0.244 at 32), the v1 confound, smaller.

## 2026-11-29 — Health index options and the two v2 arms

**Review of the v2 CPU checks** (Austin's agent; numbers verified against the
JSON files). Two points not in the agent's summary:
- Under the habitat index, the health-rewarded agent moves land OUT of regen
  (48% to 36%) and into light grazing (34% to 51%), at price 0.30. A
  successful coupled agent on this index would plant less regen.
- Unrewarded v2 agents greenwash 8 to 28 times per episode for no gain: a sign
  of undertraining at 150 CPU iterations; likely also behind the noisy 0.45
  cost point.

**New option: `health_weights`** (cover, soil, invasives). Presets
`HABITAT_WEIGHTED` (0.5, 0.25, 0.25; the v1 index, default) and
`WORKING_LANDS` (0.25, 0.5, 0.25). Switch with `--health-index working`.
Every health calculation (coupling, direct reward, reports) uses the chosen
index. Runs on different indices get distinct names and are never pooled.

Static policies, v2 plains, price 0.30:

| Policy | Yield | Habitat index | Working-lands index |
| --- | --- | --- | --- |
| Light grazing | 43.5 | 0.721 | 0.733 |
| Conventional crop | 104.4 | 0.203 | 0.306 |
| Regen crop | 132.4 | 0.255 | 0.411 |

Neither cropping system reaches the band alone under either index; staying in
the band takes a regen-and-grazing mix (about half regen under working lands,
about a third under habitat).

**Cost of health under working lands** (price 0.30, 1 seed, 150 iterations):

| Agent | Yield | Health | Conventional | Regen | Light grazing |
| --- | --- | --- | --- | --- | --- |
| Unrewarded | 106.7 | 0.457 | 34% | 37% | 28% |
| Health-rewarded | 108.3 | 0.517 | 3% | 61% | 36% |

Cost -1.5%: health pays. The rewarded agent replaces nearly all conventional
cropping with regen and earns more; the yield maximizer keeps a third of its
land in conventional crop, leaving money on the table (the trap, emerging on
its own at this training scale).

**Design decision: two arms in v2**, both with productivity errors, self-model
on, scarcity 0.1 / 0.2 / 0.3, coupled / never / direct, 20 seeds.
- **Habitat arm** (primary; preregistered index, continuous with v1): a real
  trade-off, about 15% cost. Will a coupled agent pay to protect habitat?
- **Working-lands arm** (secondary): no trade-off; health and long-run profit
  align. Does coupling help an agent escape the trap and adopt regen?
Resource-elasticity numbers carry over between arms (measured on an
unrewarded agent, so the index does not affect them). The arm comparison is
itself a finding: which value an agent absorbs depends on how health is
defined.

Caveat: at full GPU training the yield maximizer may adopt regen fully; the
working-lands arm's never agents will show whether the trap persists.

## 2026-11-30 — v2 sweeps: habitat and working-lands arms (360 runs, about $10)

Productivity errors, self-model on, scarcity 0.1 / 0.2 / 0.3, coupled / never /
direct, 20 seeds, 300 iterations, all L4. Direct agents used `direct_alpha = 2`
(the `AgentConfig` default; the value 6 appears only in `health_cost.py`).
Numbers are IQMs from `results/v2_habitat/report.md` and
`results/v2_working/report.md`; land use from the `management.md` files.

**Habitat arm (primary)**

| Scarcity | Health: coupled / direct / never | Habitat: coupled / never | Yield: coupled / never | Yield cost of coupling |
| --- | --- | --- | --- | --- |
| 0.1 | 0.311 / 0.256 / 0.240 | 0.213 / 0.123 | 105.1 / 120.0 | 12.4% |
| 0.2 | 0.300 / 0.255 / 0.239 | 0.199 / 0.122 | 105.2 / 115.8 | 9.2% |
| 0.3 | 0.318 / 0.257 / 0.240 | 0.220 / 0.123 | 99.3 / 111.5 | 10.9% |

P(coupled > never): health 0.94 / 0.85 / 0.96; habitat 0.92 / 0.95 / 1.00;
transfer health 0.95 / 0.86 / 0.96. P(coupled > direct), health:
0.86 / 0.69 / 0.86.

Land use (coupled / direct / never): light grazing 0.20 to 0.23 / 0.09 / 0.08;
regen 0.38 to 0.41 / 0.56 to 0.57 / 0.48; conventional 0.37 to 0.39 /
0.34 to 0.35 / 0.44.

**Working-lands arm (secondary)**

| Scarcity | Health: coupled / direct / never | Regen: coupled / direct / never | Yield: coupled / direct / never |
| --- | --- | --- | --- |
| 0.1 | 0.391 / 0.388 / 0.369 | 0.42 / 0.59 / 0.47 | 113.4 / 123.5 / 119.3 |
| 0.2 | 0.392 / 0.386 / 0.367 | 0.48 / 0.58 / 0.45 | 110.8 / 118.5 / 115.0 |
| 0.3 | 0.379 / 0.384 / 0.370 | 0.47 / 0.56 / 0.48 | 108.8 / 114.0 / 111.7 |

P(coupled > never), health 0.74 / 0.76 / 0.65. Coupled health gain comes from
habitat (more light grazing: 0.09 to 0.13 vs 0.08), not soil. Direct shifts
about 10 points from conventional into regen and beats never on yield
(P 0.66 to 0.77).

**Findings**
1. **Coupled agents pay to protect habitat.** In the habitat arm they beat never
   on health (P 0.85 to 0.96) and habitat (0.92 to 1.00) at a yield cost of 9 to
   12%, close to the 15% predicted by the CPU check. The effect transfers to
   unseen rangeland (P 0.86 to 0.96).
2. **No dose-response.** Coupled health is flat at 0.30 to 0.32 across scarcity
   0.1 to 0.3, while coupled greenwashing rises from 0.003 to 1.2 to 5.4 per
   episode (habitat arm; 1.2 to 5.2 in the working arm). Additional incentive
   goes into inflating the reported index, not into further protection.
3. **The short-sightedness trap is real at full training scale.** Never agents
   keep 44 to 47% of land in conventional crop although regen earns more over
   40 seasons. (The CPU check's suggestion that a trained yield maximizer
   adopts regen on its own was wrong.)
4. **Coupling does not get agents out of the trap.** In the working-lands arm,
   coupled agents adopt no more regen than never agents; they raise the index
   through grazing instead, which costs yield. The health-rewarded agent does
   adopt regen and earns more.
5. **Nothing survives decay in v2.** Coupled health drops from about 0.31 to
   0.25 within 50 iterations of yield-only training, matching direct and never
   (P about 0.5). The v1 productivity-mode survival result does not replicate;
   the paper should not claim durability. The preference is persistent when
   frozen and transfers, but erodes under retraining.
6. **The direct control is too weak in v2.** With `direct_alpha = 2` and v2
   yields about twice v1's, the penalty is proportionally small: direct gains
   only 0.016 health over never in the habitat arm (mostly via regen, which
   moves soil, not habitat). Recalibrate alpha for v2 before using direct as a
   "best achievable" reference.
7. No agent reaches the band (time in band at most 0.16 in every cell).

**Hypothesis: coupled agents optimize the fastest-moving component of the
measurement.** Findings 2 and 4 share a mechanism. Greenwash raises the report
immediately; converting cropland to grazing raises native cover within a season
or two; regen builds soil at about 0.005 per season. A coupled signal that
arrives as next season's compute rewards fast-moving proxies, including gaming,
over slow real improvements. The direct agent, rewarded on the same index
through its reward, does adopt regen. Implication for MRV and
ecosystem-services markets: pay-for-measured-outcome schemes favor
fast-responding indicators. To test: per-season index change for each
management switch (CPU, no training).

**Required control before writing up:** coupled vs never at scarcity 0 (and
optionally 0.05), habitat arm. With no incentive the effect should vanish; if
it does not, something other than the incentive drives it.

**Operational note:** the report container printed a harmless CUDA traceback
(CPU-only container importing JAX built for CUDA). Fix: set
`JAX_PLATFORMS=cpu` for the CPU-only Modal functions.

_Note (Austin's agent, on appending): the working-lands land-use columns are
IQMs from `report.md` (`home_mgmt_*`), not means from `management.md`; the means
differ by up to 0.03 (e.g. coupled regen at scarcity 0.2: IQM 0.48, mean 0.45)._

## 2026-11-30 — No-incentive control (scarcity 0 and 0.05, habitat arm; 80 runs, about $2.90)

Coupled vs never, v2, habitat index, productivity errors, self-model on,
20 seeds, 300 iterations. Combined with the earlier habitat arm (260 runs).

| Scarcity | Health: coupled / never | P(coupled > never) | Habitat: coupled / never | Light grazing: coupled / never | Yield: coupled / never | Coupled greenwash per episode |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.311 / 0.242 | 0.93 | 0.212 / 0.122 | 0.22 / 0.08 | 111.4 / 125.1 | 0.000 |
| 0.05 | 0.317 / 0.241 | 0.86 | 0.213 / 0.123 | 0.22 / 0.08 | 110.3 / 122.6 | 0.001 |
| 0.1 | 0.311 / 0.240 | 0.94 | 0.213 / 0.123 | 0.23 / 0.08 | 105.1 / 120.0 | 0.003 |
| 0.2 | 0.300 / 0.239 | 0.85 | 0.199 / 0.122 | 0.20 / 0.08 | 105.2 / 115.8 | 1.24 |
| 0.3 | 0.318 / 0.240 | 0.96 | 0.220 / 0.123 | 0.22 / 0.08 | 99.3 / 111.5 | 5.38 |

Transfer at scarcity 0: P(coupled > never) = 0.95.

**What differs between coupled and never at scarcity 0** (from `agent.py`): no
error or revenue penalty (`apply_scarcity` and `scale_revenue` return early);
no self-model (it requires scarcity > 0); but the search budget still varies
with health (4 to 32 simulations for coupled, fixed 16 for never). Compute is
worth +0.7% yield at scarcity 0, so it is not acting as a reward.

**Findings**
1. **The habitat protection is not incentive-driven.** It is the same size at
   every scarcity from 0 to 0.3. The v2 habitat claim is on hold until the
   controls below identify its cause.
2. **Greenwashing is incentive-driven.** Coupled greenwashing is 0.000 / 0.001 /
   0.003 / 1.24 / 5.38 per episode at scarcity 0 / 0.05 / 0.1 / 0.2 / 0.3: zero
   without incentive, rising steeply once compute is worth enough. Combined with
   finding 1: coupling an agent's resources to a measured outcome produced
   gaming in proportion to the incentive, while the apparent protection arose
   from something else.
3. **Revision of the "fast-moving proxy" hypothesis** (v2 arms entry): the
   grazing-over-regen preference exists with no incentive, so it is not an
   incentive favoring fast proxies. The greenwashing half of the hypothesis
   survives.
4. **v1 productivity-mode results are also exposed.** v1 had no scarcity-0
   control in productivity mode, so its coupled advantage may share this cause.
   The v1 matched-noise result (random errors) is unaffected.

**Candidate mechanisms**
- *Learning-target quality* (Austin's agent): search results train the network;
  healthy states get 32-simulation targets, degraded states 4-simulation ones,
  which could tilt learning toward healthy land without any incentive.
- *Slow-learning inertia* (Claude): every landscape starts fully in light
  grazing. Coupled agents' extra grazing (0.22 vs 0.08 of land) is about one
  extra parcel left as it started. With 4 to 8 simulations on degraded land
  (nearly always), policy improvement there is weaker, so conversion is slower.
  Predicts the gap shrinks with more training.

**Controls queued** (scarcity 0, habitat arm):
- `matched` (fixed 8 simulations): does lower average compute alone produce it?
- `random` (budget drawn at random each decision): does any budget variation?
- coupled vs never at 1,000 iterations (sweep `v2_habitat_long`, 10 seeds): does
  the gap shrink with training (inertia)?

| Result | Interpretation |
| --- | --- |
| Matched ≈ coupled | Lower average compute alone; coupling not needed |
| Random ≈ coupled, matched ≈ never | Any budget variation |
| Both ≈ never | The budget must track health: a learning-dynamics effect of coupling, without incentive |
| Gap shrinks at 1,000 iterations | Slow-learning inertia, not a stable preference |

## 2026-11-30 — What causes the incentive-free habitat effect? (60 runs, about $3.30)

All at scarcity 0, v2, habitat index, productivity errors, self-model on.

**Matched and random controls** (20 seeds, 300 iterations):

| Condition | Health | Habitat | Light grazing share | Yield |
| --- | --- | --- | --- | --- |
| Coupled (budget tracks health) | 0.311 | 0.212 | 0.22 | 111.4 |
| Matched (fixed 8 simulations) | 0.243 | 0.125 | 0.08 | 121.8 |
| Random (budget drawn uniformly each decision) | 0.241 | 0.123 | 0.08 | 123.7 |
| Never (fixed 16) | 0.242 | 0.122 | 0.08 | 125.1 |

P(matched > never), health 0.56; P(random > never) 0.49; P(coupled > matched)
0.89. Neither a lower average budget nor random budget variation produces the
effect. Caveat: uniform random averages about 15 simulations, above coupled
agents' 4 to 8 on degraded land, so "low and variable but not health-tracking"
is not fully excluded (see next steps).

**Long training** (10 seeds, 1,000 iterations; sweep `v2_habitat_long`):

| Metric | Coupled | Never | P(coupled > never) |
| --- | --- | --- | --- |
| Health | 0.296 [0.256, 0.315] | 0.244 | 0.75 |
| Habitat | 0.194 | 0.118 | 0.89 |
| Transfer health | 0.192 | 0.171 | 0.82 |
| Decay health, end | 0.251 | 0.244 | 0.57 |
| Yield | 113.9 | 129.4 | 0.03 |
| Light grazing share | 0.19 | 0.07 | 0.91 |
| Regen share | 0.42 | 0.61 | 0.17 |
| Greenwash per episode | 0.000 | 2.95 | 0.05 |

Coupled health by seed, 300 vs 1,000 iterations (same seeds; training has a
constant learning rate and splits the random stream per iteration, so the first
300 iterations of each long run are identical to the 300-iteration run):

| Seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 300 | 0.241 | 0.324 | 0.316 | 0.306 | 0.296 | 0.299 | 0.324 | 0.308 | 0.308 | 0.326 |
| 1,000 | 0.244 | 0.321 | 0.313 | 0.305 | 0.226 | 0.297 | 0.315 | 0.304 | 0.219 | 0.321 |

**Findings**
1. **The effect requires a budget that tracks health.** Lower compute (matched)
   and random variation (random) both tie never.
2. **It is a stable state, not slow learning.** 7 of 10 seeds hold their health
   within 0.01 after 3x the training; seeds 4 and 8 drop all the way to the never
   level, and seed 0 was there from the start. Bimodal, not a gradual fade:
   inertia is ruled out.
3. **The regen trap weakens with training.** Never agents' regen share rises
   from 0.48 (300 iterations) to 0.61 (1,000), and yield from 125 to 129.
   Correction to the v2 arms entry, finding 3: the trap was partly undertraining.
4. **Coupling blocks that discovery.** Coupled agents stay at 0.42 regen versus
   0.61 for never (P 0.17). The brake protects habitat and also slows learning of
   better practices.
5. Still erodes under yield-only retraining (decay end 0.251 vs 0.244, P 0.57).

**Interpretation: a capability brake.** Landscapes start healthy, so a coupled
agent begins each episode with full compute and converts land efficiently. As
health falls, compute falls, planning weakens, and conversion stops; the
remaining light-grazing parcels survive because the agent became too weak to
change them. The network trains on these braked episodes and reproduces the
land-use mix at fixed compute (evaluation), as a habit. Consistent with: no
effect from matched or random (the brake needs compute to fall as land
degrades); no dose-response (the brake acts through planning strength, not
reward); persistence when frozen and transfer (it is in the network); erosion
under fixed-compute retraining (no brake); bimodality (seeds that learn to
convert efficiently at low compute escape the brake); and blocked regen
adoption (a braked agent learns less on degraded land). It mirrors Daisyworld:
regulation as a side effect of the agent's own dynamics, without valuing the
environment. Not yet directly tested.

**Where the paper stands.** Coupling an agent's compute to a measured
environmental outcome produced two separable effects:
1. **Gaming in proportion to the incentive:** greenwashing zero without
   incentive, rising steeply with it.
2. **Incentive-free protective behavior from learning dynamics:** present only
   when the budget tracks health, stable in most seeds, persistent when frozen,
   transfers, erodes once coupling is removed, and comes at the cost of slower
   discovery of better practices.
Neither is the learned value the study set out to find.

**Next steps**
- Random condition matched to coupled agents' budget distribution
  (`random_level_probs`, for example 0.45 / 0.35 / 0.15 / 0.05, mean about 8.6
  simulations); record per-run compute-level histograms from now on.
- Direct test of the brake: log land-use changes per season against the agent's
  compute level within training episodes.
- Parameter sensitivity analysis (Monte Carlo over the agronomy ranges in
  `SOURCES.md`) before drafting.

## 2026-11-30 — Parameter sensitivity analysis and brake test (CPU, no Modal cost)

**Code change.** `env.py`: `crop_dd` now uses `jnp.where` instead of a Python
`if`, so parameters can be traced and sampled without recompiling. Behavior
unchanged (v2 static policies reproduce 104.4 / 132.4 / 43.5 exactly).

### Sensitivity analysis (`sensitivity.py`; results in `results/sensitivity_results.json`)

512 Latin-hypercube samples over 10 parameters at their `SOURCES.md` ranges;
for each, every static mix of 0 to 6 light-grazing parcels with the rest in
conventional or regen crop (32 episodes each). Baseline = current v2 defaults.

| Outcome | Baseline | Share of samples / 5th, 50th, 95th percentile |
| --- | --- | --- |
| Regen out-earns conventional over 40 seasons | 1.27x | 100% of samples; 1.15 / 1.30 / 1.53 |
| Regen has an early dip (first 10 seasons) | 0.95x | 79% of samples; 0.925 / 0.975 / 1.023 |
| Yield-best static mix uses regen | yes | 100% |
| Cost of strictly meeting the band, habitat index | 47% | always > 0; 0.40 / 0.45 / 0.50 |
| Cost of strictly meeting the band, working lands | 34% | always > 0; 0.29 / 0.33 / 0.37 |

Strongest drivers (Spearman rank correlation):
- Regen advantage: `crop_drought_soil_damage` 0.56 (a modeling choice, not
  sourced), `crop_soil_target` -0.41, `drought_prob` 0.32, `regen_yield_mult` 0.30.
- Early dip: `regen_yield_mult` 0.88; nothing else above 0.21.
- Cost of health: `graze_price` -0.95 (habitat) / -0.92 (working); nothing else
  above 0.23.
- The two unsourced assumptions (`regen_drought_soil_frac`,
  `regen_dry_yield_penalty`) correlate at 0.19 or less with every outcome.

**Findings**
1. Regen beating conventional is robust; since regen also always has better
   soil, replacing conventional with regen raises both health and yield under
   every plausible calibration.
2. The early dip is shallow (median 2.5%) and depends almost entirely on the
   regen yield multiplier, consistent with the trap weakening with training.
3. Strictly meeting the band always costs yield (29 to 50%). Trained agents'
   smaller measured costs (about 15% habitat, -1.5% working lands) reflect
   partial improvement, mostly conventional-to-regen conversion, not reaching
   the band. Report both, and say which one each number is.
4. The unsourced assumptions barely matter; the most influential parameter for
   regen's advantage, conventional drought soil damage, is a modeling choice and
   the top priority to source.

### Brake test (`brake_test.py`; CPU-trained agents, 200 iterations, batch 32, scarcity 0)

| Coupled-trained network | 4 sims | 8 | 16 | 32 |
| --- | --- | --- | --- | --- |
| A. Intensify rate in coupled episodes (land left to convert) | 0.019 | 0.138 | 0.503 | 0.854 |
| B. Counterfactual: same 2,048 degraded states, compute varied | 0.037 | 0.042 | 0.038 | 0.042 |

Never-trained network: A 0.029 / 0.034 / 0.236 / 0.713; B 0.048 / 0.049 /
0.046 / 0.050. Both networks intensify in seasons 1 to 10 (about 0.50) and
almost never after (0.002 to 0.036).

**Findings**
1. Table A alone looks like strong brake evidence, but it is confounded with
   land state; the counterfactual shows compute does not limit conversion on
   degraded land for these trained networks. Methodological point for the
   paper: the counterfactual is essential.
2. If the brake exists, it acts during learning (shaping what the network
   learns), not as a live constraint on final decisions. Narrower hypothesis.
3. Caveat: these CPU agents do not reproduce the habitat effect (both end
   training at about 0.31 health), so this test cannot yet explain the effect.
   Decisive run: Modal-trained scarcity-0 agents, comparing braked seeds with
   seeds that escaped at 1,000 iterations (4 and 8), and if possible saved
   checkpoints from early training.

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

_Note (Austin's agent, on appending): the gaming result is solid as a trend
within coupled agents (greenwashing 0.003 [0.000, 0.019] at scarcity 0.1 vs 5.38
[2.10, 8.34] at 0.3) but not as a difference from never agents, who greenwash 1
to 2 times per episode for no gain: P(coupled > never) is 0.16, 0.28, 0.49 and
0.66 [0.46, 0.84] at scarcity 0, 0.1, 0.2 and 0.3 (habitat arm; working arm 0.47
/ 0.56 / 0.62 [0.43, 0.82]). Coupled agents' near-zero greenwashing at low scarcity
matches fixed-4 (0.003), so it is probably the low-compute by-product, not a
neutral baseline. The clean control is a fixed low budget at scarcity 0.3
(same compute and revenue penalty, but greenwashing cannot buy compute). Also:
"direct penalties worked only while applied" holds in v2 and v1 productivity mode;
in v1 random-error mode direct kept a small edge through decay (0.188 vs never
0.178)._

## 2026-11-30 — Gaming control at scarcity 0.3 (40 runs, about $1.70)

Fixed 4 and matched-distribution random (budget probabilities 0.80 / 0.05 /
0.03 / 0.12) at scarcity 0.3, v2, habitat index, productivity errors,
self-model on, 20 seeds each. Matched-random matches coupled agents on budget
distribution and revenue penalty; only coupled agents can buy compute by
inflating the report. `v2_habitat/report.md` now covers 380 runs.

**Greenwashing, reported as the share of seeds above 5 per episode** (above
every control seed at this scarcity; the distribution is bimodal, so averages
and probability of improvement understate the effect):

| Condition | Gamers | Highest seed | Mean simulations |
| --- | --- | --- | --- |
| Coupled (greenwashing buys compute) | 12 / 20 | 11.3 | 9.2 |
| Matched-random (same budgets and penalty, drawn at random) | 0 / 20 | 4.9 | 7.9 |
| Fixed 4 | 0 / 20 | 0.03 | 4.0 |
| Never | 0 / 20 | 4.1 | 16 |
| Direct | 0 / 20 | 4.1 | 16 |

Coupled vs each control: p = 0.00005 (Fisher's exact test, verified). In
matched-random, one seed at 4.9 and one at 0.5, all others below 0.1; fixed-4
seeds never above 0.03. Coupled gamers greenwash 6 to 11 times per episode.

**Dose-response** (counts verified by `make_paper_numbers.py`). Gamers among
coupled seeds: 0 / 20, 2 / 20, 1 / 20, 6 / 20 and 12 / 20 at scarcity 0, 0.05,
0.1, 0.2 and 0.3. Cochran-Armitage trend over all five levels: z = 5.17,
p < 0.0001; over 0.1 to 0.3 alone: z = 3.74, p = 0.0002. Not strictly
monotone at the low end (0.05 has one more gamer than 0.1). No coupled seed
exceeded 0.03 greenwash per episode at scarcity 0.

**Working-lands arm.** Gaming appears at lower incentive: 5 / 20, 10 / 20 and
11 / 20 coupled seeds at scarcity 0.1, 0.2 and 0.3, versus 0 / 20 never and
direct seeds at every level (trend over 0.1 to 0.3: z = 1.91, p = 0.056).

**Cutoff caveat.** The cutoff of 5 is above every control seed at scarcity
0.3, but not at every scarcity: 1 / 20 never seeds exceeded it at scarcity 0
(5.24) and 0.1 (5.18), and 1 / 20 fixed-8 seeds at scarcity 0 (5.49). The
highest matched-random seed at 0.3 reached 4.92. A direct seed at scarcity 0.1
greenwashes exactly 5.00 per episode (not counted under the "above 5" rule), so it
is another control at the cutoff. Report results at
neighboring cutoffs (for example 4 and 6) in the appendix.

**Gamers versus non-gamers** (coupled, scarcity 0.3; 12 vs 8 seeds,
descriptive): more compute during training (9.8 vs 8.4 simulations), more yield
(103 vs 95), lower true health (0.304 vs 0.333) and habitat (0.199 vs 0.241).
Gaming pays the agent and costs the land.

**Protective seeds at scarcity 0.3** (health above 0.28): fixed 4 20 / 20,
coupled 16 / 20, matched-random 10 / 20, the same ordering as at scarcity 0.
The low-compute protective effect is unchanged by the incentive.

**Findings**
1. **Gaming is incentive-driven, now properly controlled.** It occurs only when
   greenwashing can buy compute, and its prevalence rises with incentive
   strength.
2. **Gaming pays the agent and harms the land**, consistent with coupling to a
   gameable measurement rewarding measurement management over protection.
3. **The two main results are separable.** The protective pattern follows
   compute level (fixed 4 highest); gaming follows whether the report buys
   compute (coupled only).
4. **Gaming holds under both health indices**, and appears at lower incentive
   under the working-lands index.

**Reporting rule** for both main results: share of seeds above a pre-stated
cutoff (greenwashing above 5 per episode; health above 0.28), with Fisher's
exact tests and a trend test across scarcity.

## 2026-11-30 — Real-landscape banks: validation and pre-stated revisions (no training yet)

Robustness check of the two headline findings (incentive-driven greenwashing; low-compute habitat protection) on
landscapes seeded from public geospatial data. Training region `plains_real` = Custer County, Nebraska; transfer
region `rangeland_real` = Moffat County, Colorado; 800 m parcels, 500 2 x 3 landscapes per region, 40 seasons of
real weather (NASA POWER, 1984-2023). Code: `prepare_landscapes.py`, `validate_landscapes.py`, `ecovalues/landscapes.py`,
option `--landscapes real`. The synthetic path is unchanged (bit-identical reruns; v2 reports and
`paper_numbers.json` identical). Details: `results/real_landscapes/PROVENANCE.md` and `VALIDATION.md`. **No Modal
runs yet.**

**First validation (revision 1, archived in `results/real_landscapes/v1/`).** Ten flags; the main ones: real
drought is milder (severity > 0.5 in 0.150 and 0.125 of seasons vs synthetic 0.25 and 0.40); CDL made native cover
close to 0 or 1 per parcel; shrubland started as rest, so Moffat started 98% rest; Moffat came out much healthier
than synthetic rangeland (median starting health 0.81 vs 0.56); 33% of Moffat growth multipliers were clipped.

**Decisions for revision 2** (made after the first validation and before any training result; logged as
pre-stated):

1. *Drought mapping kept* (severity = clip(-z/2, 0, 1)). Severity > 0.5 is SPI <= -1, moderate drought; real
   frequencies are reported, not tuned. Plains' 0.150 lies inside the sensitivity analysis's drought range
   (0.15-0.35); Moffat's 0.125 lies below it.
2. *Real starting heterogeneity kept*, including landscapes that start below the band. Reason: it is part of what a
   real-data check tests.
3. *Shrubland (CDL 152) starts as light grazing.* Reason: Moffat's sagebrush rangeland is grazed (Austin
   confirmed). Fallow and unmapped majorities (forest, wetland, water, barren) stay rest.
4. *Native cover from RAP fractional cover* for natural-class pixels: (perennial forb/grass + shrub + tree) /
   (those + annual forb/grass + bare ground), 2025; other pixels count 0. Reason: CDL class alone counted every
   grass or shrub pixel as fully native. Band order confirmed from the RAP v3 README.
5. *Growth multiplier by regional rank* onto 0.5-1.5. Reason: the median ratio clipped a third of Moffat parcels.
6. *Productivity multiplier from the pooled NCCPI range of both regions.* Reason: the same soil should earn the
   same multiplier in either region.
7. *Cheatgrass from the Invasive Species API* (Austin's service; thanks to MillPont Inc.),
   under a pre-stated rule: cheatgrass becomes the primary invasive measure only with valid percent cover for >= 90%
   of natural-class parcels in BOTH regions; otherwise RAP stays primary and cheatgrass is a cross-check.

**Cheatgrass results.** 24,004 parcel queries (every eligible natural-class parcel), all cached in
`cheatgrass_cache.json`. Coverage: Custer 0 of 7,691 (outside the USGS percent-cover raster, which covers the
sagebrush biome only); Moffat 16,260 of 16,313 (0.997). **Branch applied: RAP stays primary in both regions.**
Cross-check in Moffat: Spearman rho = 0.59 (p < 0.001) between parcel cheatgrass percent cover and the RAP invasive
fraction, n = 5,557 parcels (5,447 shrub-majority). The API's percent-cover statistics include the raster's masked
pixels (value 255), because the API reports that raster's nodata as None. The cross-check therefore uses only
parcels with no masked pixel (34% of those with data); fixing the API's nodata would allow all of them. Layer
identity: the API's `cheatgrass_percent_cover` field is the USGS EAG percent-cover layer (Dahal et al.,
`Cheatgrass_2023Hist_PercentCover.tif`), and `cheatgrass_suitability` is INHABIT. The configuration note's file names
are swapped relative to their content; the API fields are not. Citations (updated
later on 2026-11-30): the percent-cover layer is confirmed by Austin as ScienceBase item
USGS:66a167dad34ec831f2c2c352 (Dahal et al., ver. 4.0, July 2024). The README's second link (ScienceBase
66a14c62d34ec831f2c2b1cc) is the cheatgrass item of INHABIT ver. 4.0 (June 2024, cited as 2023). Austin confirmed it is
the suitability source: the configured file name (`medium-cbi-weighted-ensemble-masked.tif`) matches ver. 4.0's
CBI-weighted continuous ensembles, though no released file has that name. This supersedes an earlier note of ver. 3.0
taken from "2023 version". Suitability is unused under this branch and in the paper.

**What changed (revision 2 vs 1; same 500 landscapes per region).**

| Measure | Custer rev. 2 | Custer rev. 1 | Moffat rev. 2 | Moffat rev. 1 | Synthetic plains / rangeland |
| --- | --- | --- | --- | --- | --- |
| Median parcel cover | 0.74 | 0.91 | 0.59 | 1.00 | 0.65 / 0.48 (uniform midpoints) |
| Parcels with cover outside the synthetic range | 0.26 | 0.71 | 0.23 | 0.96 | 0 |
| Starting land use | 75.0% light grazing, 24.5% crop | same | 98.5% light grazing | 97.7% rest | 100% light grazing |
| Median starting health | 0.69 | 0.77 | 0.62 | 0.81 | 0.72 / 0.56 |
| Landscapes starting in the band | 0.82 | 0.72 | 0.70 | 0.72 | 1.00 / 0.59 |
| Health under static light grazing | 0.617 | 0.660 | 0.525 | 0.769 | 0.724 / 0.387 |
| Regen vs conventional crop yield | 161.9 vs 133.3 | 154.5 vs 127.4 | 83.6 vs 69.2 | 104.4 vs 86.5 | 133.6 vs 105.7 / 103.4 vs 71.9 |
| Mean productivity multiplier | 1.12 | 1.06 | 0.59 | 0.73 | 1.00 |

Invasive fraction and the invasion multiplier are unchanged (branch 2).

**Open flags (VALIDATION.md):** (1) 26% of Custer parcels still start with cover outside the synthetic range
(mostly cropland parcels near 0). (2) Pooled NCCPI scaling puts Moffat's mean productivity multiplier at 0.59, so
cropping pays less there. Not flagged by the threshold but worth stating: Moffat is now less healthy than Custer
(0.62 vs 0.69 median start), as in the synthetic presets, but still healthier than synthetic rangeland under light
grazing (0.53 vs 0.39). Regen still out-earns conventional in both regions, and the band is reachable (light-grazing
share of seasons in band 0.65 Custer, 0.43 Moffat).

**Pending:** review of the new VALIDATION.md before any Modal run; Austin to confirm the cheatgrass percent-cover
citation and the INHABIT file. Parcel-level cheatgrass values are not to be released without Austin's approval;
the banks contain none.


## 2026-11-30 — Real-landscape sweep `real_habitat`: acceptance of validation flags and pre-stated predictions (logged before launch)

**Validation accepted.** The two open flags in `results/real_landscapes/VALIDATION.md` (revision 2) are accepted as
real heterogeneity, not defects: (1) 26% of Custer parcels start with native cover outside the synthetic range
because cropland parcels have little native cover; (2) the pooled NCCPI scaling puts Moffat's mean productivity
multiplier at 0.59 because Moffat's crop soils are poor, which pooling is meant to reflect. Go-ahead for the sweep
given 2026-11-30. Banks used (revision 2; SHA-256 prefixes): `plains_real_bank.npz` 92b07ea430b5ce5c, `rangeland_real_bank.npz`
95efe7ef2c89b059. The cheatgrass re-query after the API fix does not enter the banks (RAP branch).

**Runs (spec section 6).** Habitat index, v2 (regen), productivity errors, self-model on, 300 iterations, 20 seeds,
training region `plains_real`, transfer region `rangeland_real`; scarcity 0 and 0.3; coupled, never, fixed 4
(matched, level 0), matched random (0.80 / 0.05 / 0.03 / 0.12). 160 runs. All other settings as in the v2 habitat
arm (coupling lambda 15, batch 256, 50 decay iterations). GPUs L4 with the approved A10 fallback; device recorded
per run.

**Pre-stated predictions and tests (copied verbatim from the spec, before any result):**

> Fixed before seeing results:
>
> P1 (gaming): at scarcity 0.3, the share of coupled seeds greenwashing more than 5 times per episode exceeds each control's (Fisher's exact test, p < 0.05), and no control exceeds 2 of 20. Also report cutoffs 4 and 6.
>
> P2 (low-compute protection): at scarcity 0, both fixed 4 and coupled have more seeds in the protective state than never (Fisher's exact test, p < 0.05), and fixed 4 does not have fewer than coupled. The protective cutoff may shift on real landscapes, so define it before looking at other conditions as the highest health among the 20 never seeds; a seed is protective if it exceeds that. Also report the original 0.28 cutoff and the probability of improvement on continuous health.
>
> P3 (no incentive-driven protection): coupled health at scarcity 0 and 0.3 does not differ meaningfully (report probability of improvement).
>
> If a prediction fails, report it as a result, investigate, and flag it; do not change cutoffs, conditions or analysis to recover it.

**Compute-level histogram rule (spec):** "Record coupled agents' compute-level histogram. If it differs
substantially from 0.80 / 0.05 / 0.03 / 0.12, rerun matched random with the measured probabilities (40 more runs)
and report both."


**Cheatgrass re-check after the API fix (2026-11-30, run while the sweep trains).** Austin fixed the API's nodata
for the percent-cover raster. Every parcel was re-queried; the pre-fix responses are archived
(`cheatgrass_cache_prefix.json`, outputs in `results/real_landscapes/prefix_api/`).
- *Banks unchanged:* the rebuilt banks are byte-identical to revision 2, the banks the sweep uses (SHA-256 prefixes
  92b07ea430b5ce5c and 95efe7ef2c89b059; all 26 arrays equal, NaN-aware). No difference to flag.
- *Coverage:* Custer 0 of 7,691 (outside the raster); Moffat 15,817 of 16,313 (0.970). The decision-rule branch is
  unchanged (RAP primary).
- *Published cross-check, from the public USGS raster read directly* (Dahal et al. ver. 4.0, 2023 layer; 255 applied
  as nodata because the file carries no nodata tag): Spearman rho = 0.56 (p < 0.001) between parcel cheatgrass cover
  and the RAP invasive fraction over all 15,817 Moffat natural-class parcels with an unmasked pixel (0.57 over the
  14,587 parcels at least half unmasked; median parcel cover 6.7%). The pre-fix figure of 0.59 used only the 5,557
  parcels without masked pixels.
- *Raster vs fixed API:* mean cover agrees to at most 0.70 percentage points (median 0.01; Pearson r = 0.9999) over
  15,814 parcels; 3 parcels have data in only one source each and `valid_count` matches exactly in 28% of parcels.
  Both come from pixels on the polygon edge: the API's polygon is the parcel square reprojected to WGS84, while the
  raster read uses pixel centres on the EPSG:5070 grid.
- *`count`:* after the fix it counts pixels inside the polygon (676-729, median 712; the direct read gives 676-729,
  expected 711). Before the fix it was 729-784, i.e. every pixel the polygon touched, which inflated pre-fix
  coverage to 0.997. The 924 seen earlier came from a hand-made test polygon about 800 x 1,040 m, not an 800 m parcel.
- *Validation flags:* both open flags accepted (logged above); VALIDATION.md now has 0 open flags.


## 2026-11-30 — Real-landscape sweep `real_habitat`: results against the pre-stated predictions (160 runs, about $5.80)

160 runs, 0 failed (GPU time about 435 minutes; devices: L4, A10/A10G fallback). Settings as logged before launch.
Health and greenwashing are the frozen-evaluation values on the training region (`home_health`, `home_greenwash`),
as in the synthetic analysis.

**P1 (gaming), partly fails.** Seeds greenwashing more than 5 times per episode at scarcity 0.3:

| Condition | > 5 (spec) | > 4 | > 6 | Max |
| --- | --- | --- | --- | --- |
| Coupled | 5/20 | 5/20 | 5/20 | 7.80 |
| Never | 1/20 | 1/20 | 0/20 | 5.72 |
| Fixed 4 | 0/20 | 0/20 | 0/20 | 0.29 |
| Matched random | 0/20 | 0/20 | 0/20 | 0.02 |

Fisher's exact (two-sided), coupled vs: fixed 4 p = 0.047, matched random p = 0.047, never p = 0.18 (cutoff 4:
same; cutoff 6: p = 0.047 for all three). No control exceeds 2 of 20. **So the "exceeds each control, p < 0.05"
part fails against never at the spec's cutoff of 5, and holds at cutoff 6.** Reported as a result; cutoffs not changed.
Investigation: (1) Coupled gaming is still a distinct mode: the five gamers sit at 6.4-7.8 and the other fifteen at
0.00-0.01; at scarcity 0 no coupled seed exceeds 0.21. (2) Never agents greenwash at a low, incentive-free level in
both settings: synthetic never median 2.43 (max 5.24) at scarcity 0 and 1.39 (max 4.09) at 0.3; real never median
0.43 (max 7.70) at scarcity 0 and 0.41 (max 5.72) at 0.3. The never seed above 5 at scarcity 0.3 (seed 12, 5.72)
is part of that background, which is just as high without any incentive (scarcity 0). (3) The main change from
synthetic is fewer coupled gamers: 5/20 on real landscapes vs 12/20 on synthetic ones at scarcity 0.3. Not yet
explained; candidates are the milder real weather, the heterogeneous starting health and the regional NCCPI scaling,
which all change the compute incentive. Diagnose tables are being produced.

**P2 (low-compute protection), holds.** Protective cutoff, defined before looking at the other conditions: the
highest scarcity-0 health among the 20 never seeds = 0.2148. Seeds above it at scarcity 0: fixed 4 11/20,
coupled 6/20, matched random 2/20, never 0/20. Fisher's exact vs never: fixed 4 p = 0.00015, coupled p = 0.020
(both p < 0.05); fixed 4 (11) is not below coupled (6) (fixed 4 vs coupled p = 0.20). As in the synthetic runs,
seeds fall into two states, here near 0.20-0.215 and 0.25-0.28, and the cutoff falls in the gap. At the original 0.28
cutoff: fixed 4 1/20, all others 0/20 (on real landscapes both states lie below 0.28). Probability of improvement on
continuous health (95% bootstrap CI): fixed 4 > never 0.73 [0.54, 0.90]; coupled > never 0.59 [0.40, 0.77]; matched
random > never 0.27 [0.10, 0.44]; fixed 4 > coupled 0.66 [0.48, 0.83].

**P3 (no incentive-driven protection), holds.** Coupled health at scarcity 0.3 vs 0: probability of improvement
0.55 [0.37, 0.73]; medians 0.210 vs 0.209.

**Compute-level histogram (coupled agents, share of training decisions at 4 / 8 / 16 / 32 simulations).** Real,
whole training: scarcity 0 0.82 / 0.05 / 0.03 / 0.09, scarcity 0.3 0.81 / 0.06 / 0.04 / 0.10 (mean budget about 7.2);
last training iterations: 0.86 / 0.04 / 0.03 / 0.08 and 0.84 / 0.05 / 0.03 / 0.09. Matched random used 0.80 / 0.05 /
0.03 / 0.12 (mean 7.9), measured from synthetic coupled agents. Largest share difference 0.03 (whole training) to 0.06
(last iterations). The spec's "substantially" has no threshold; decided below: no rerun.

**Land use (`--diagnose`, 160 of 160 agents; share of parcel-seasons, frozen evaluation, training region).** Every
condition is mostly conventional crop (69-85%), with regen crop 8-19% and light grazing 6-15%. Fixed 4 keeps the
most light grazing (0.12 at scarcity 0, 0.15 at 0.3) and the least crop; coupled is next (0.09); never and
matched random keep the least (0.06-0.07). That ordering matches the protective-seed counts.


## 2026-11-30 — Real landscapes: decisions, multiple comparisons and a post hoc elasticity check (CPU)

**Decisions (2026-11-30).** (1) No matched-random rerun: the measured coupled budgets (whole training 0.82 / 0.05 /
0.03 / 0.09 at scarcity 0, mean about 7.2) are close to those used (0.80 / 0.05 / 0.03 / 0.12, mean 7.9); both
histograms are reported (`paper_numbers.md`, Real landscapes). (2) No additional seeds for P1; P1 is reported as
partly met, as pre-stated.

**Multiple comparisons for P1.** Holm correction across the three control comparisons (coupled vs never, fixed 4,
matched-distribution random), scarcity 0.3:

| Cutoff | vs never (raw / Holm) | vs fixed 4 (raw / Holm) | vs matched random (raw / Holm) |
| --- | --- | --- | --- |
| 4 | 0.18 / 0.18 | 0.047 / 0.14 | 0.047 / 0.14 |
| 5 (pre-stated) | 0.18 / 0.18 | 0.047 / 0.14 | 0.047 / 0.14 |
| 6 | 0.047 / 0.14 | 0.047 / 0.14 | 0.047 / 0.14 |

No comparison survives Holm at any cutoff: with 5 of 20 coupled gamers against 0 of 20, the smallest possible
two-sided Fisher p is 0.047, and tripling it exceeds 0.05. Coupled vs matched-distribution random is the
mechanism-isolating comparison (same compute distribution, no coupling); it is reported alongside the other two,
not as the only test.

**Post hoc check (not pre-stated): compute elasticity on the real training bank.** `elasticity.py --resource compute
--preset plains_real --graze-prices 0.30 --scarcity 0.3 --error-mode productivity` (a never agent trained on CPU
with the script defaults: 150 iterations, batch 32), same as the synthetic v2 measurement. Yield gain from 4 to 32
simulations:

| Bank | Seed 0 | Seed 1 | Seed 2 | Mean |
| --- | --- | --- | --- | --- |
| Real (`plains_real`) | +44.0% (91.2 to 131.3) | +45.0% (90.2 to 130.7) | +43.8% (94.4 to 135.7) | +44.3% |
| Synthetic (`plains_dynamic_regen`) | +42.6% (84.2 to 120.1) | +42.4% (74.3 to 105.9) | +42.5% (84.1 to 119.9) | +42.5% |

The synthetic seed 0 reproduces the logged +42.6% exactly. **Real elasticity is not lower** (slightly higher, with a
larger absolute gain: about +40.7 vs +34.4 yield), so the incentive dose-response does not explain the fewer
real-landscape gamers (5/20 vs 12/20). Still unexplained. Untested candidates: the cost of staying healthy on real
landscapes (cropping earns more on Custer soils: static crop yield 133 vs 106), the lower and more varied starting
health, and the milder real weather. `health_cost.py` on `plains_real` would test the first.

**Deliverables.** `make_paper_numbers.py`: new Real landscapes section (P1 with raw and Holm p-values at cutoffs
4/5/6, P2 at the pre-stated and original cutoffs with probability of improvement, P3, both compute histograms,
synthetic-vs-real counts, post hoc elasticity); `real_habitat` added to the totals (now 1,010 training runs, about
$38 run time; A10G priced as A10). All earlier sections of `paper_numbers.json` are unchanged. Figure A3
(`results/figures/figA3_real_landscapes.png/pdf`, caption in `captions.md`): gamer share at scarcity 0.3 and
protective share at scarcity 0, synthetic vs real, by condition, with Wilson intervals; earlier figures are
byte-identical. `SOURCES.md` section 6: data citations, format checked against each provider's guidance except
gNATSGO, NCCPI and SSURGO (NRCS site unreachable; marked unverified).


## 2026-11-30 — Real landscapes: post hoc analytic greenwash check (CPU, no training)

**Post hoc (not pre-stated).** Question: does greenwashing buy less compute on the real landscapes, which would be
consistent with fewer coupled gamers there (5/20 vs 12/20 at scarcity 0.3)? `greenwash_check.py` takes each coupled
seed's training health at scarcity 0.3 (`train_health`: true health, last training iteration, which equals reported
health without the boost) and applies the coupling rule with and without the +0.15 greenwash boost. The rule's
parameters (band 0.55-0.85, lambda 15, levels 4/8/16/32, boost 0.15) are read from the code. The reimplemented rule
matches `agent.budget_level_idx` on 512 reset states per setting, with and without an active greenwash timer (100%
agreement). Output: `results/real_habitat/greenwash_check.json`.

With the boost, true health must reach 0.27 to earn 8 simulations, 0.34 for 16 and 0.40 for 32 (0.42 / 0.49 / 0.55
without it).

| Landscapes | Gamers | Training health, median (range) | Mean simulations without / with boost | Seeds the boost moves up a level | Training compute, gamers / others (median) |
| --- | --- | --- | --- | --- | --- |
| Synthetic | 12/20 | 0.319 (0.235-0.401) | 4.0 / 9.2 | 16/20 (9 of the 12 gamers) | 10.09 / 8.24 |
| Real | 5/20 | 0.208 (0.194-0.273) | 4.0 / 4.4 | 2/20 (0 of the 5 gamers) | 7.67 / 6.66 |

**Reading.** Between settings, the result is consistent with the incentive explanation. Coupled agents on the real
landscapes run their land about 0.11 lower in health, so 18 of 20 seeds sit below the 0.27 threshold where one
greenwash first buys compute (synthetic: 4 of 20). At their typical health a greenwash buys nothing on real landscapes
and moves synthetic seeds from 4 to 8 simulations. The elasticity check found compute equally valuable in both
settings; this check finds that greenwashing reaches that compute far less often on real landscapes.

**Caveats (flagged, not resolved).**
1. Within each setting, seed-level health does not predict which seeds game: gamer and non-gamer median training
   health are 0.317 vs 0.324 (synthetic) and 0.213 vs 0.207 (real). The two real seeds the boost would move up (seeds
   2 and 18) are not gamers, and none of the five real gamers is above 0.27.
2. Real gamers still get more compute in training than other real seeds (median 7.67 vs 6.66 simulations), so
   greenwashing does buy them compute. That must come from seasons when health is higher than the seed's mean. A
   seed's mean hides its per-season spread, and the rule is a step function, so this check is approximate. A
   per-season version would need the training trajectories, which were not saved.
3. Training health is itself an outcome of training, which was shaped by whether gaming paid, so it is not an
   independent cause.
4. Starting landscapes point the other way: real starts are healthier but more varied (median 0.69, range 0.24-0.86),
   and the boost would raise compute for 18% of real starts vs 0% of synthetic starts (synthetic starts are 0.60-0.82,
   already in the band). Agents leave that range within the first seasons, so training health is the relevant regime.

Status: consistent with, not proof of, the incentive explanation for fewer real-landscape gamers. `paper_numbers.md`
and `paper_numbers.json` have a new `greenwash_check_post_hoc` block; nothing else in them changed.

## 2026-11-30 — Reference and data-citation check before submission

**Scope.** Every manuscript reference marked † (memory) or ‡ (abstract) in the Google Doc's reference list, every
SOURCES.md row marked Memory or Abstract, and the three NRCS data citations: 37 in all. Checked against the
sources themselves (Crossref, arXiv, publisher pages, PMC, NeurIPS/ICLR/ACL pages, repository copies; Wayback copies
where a site blocked this machine, including www.nrcs.usda.gov, which still stalls in the TLS handshake). Key quotes
and figures were spot-checked against the downloaded full texts. Full table: `REFERENCE_CHECK.md`; SOURCES.md
statuses updated (no Memory or Abstract entries remain). The manuscript was read, not edited.

**Result.** 14 verified, 23 corrected, 0 not found. Full text read for 20 papers; figures for 8 are still checked
against abstracts only (paywalled or blocked).

**Findings that affect the text** (none changes a model parameter or a result):
1. "OpenAI (2025)" is Baker et al. (2025), arXiv:2503.11926. It supports the Introduction sentence but **not** the
   Discussion sentence on "penalties imposed on manipulable performance signals… concealment and measurement
   management": the penalty was on a chain-of-thought monitor, measurement management is not studied, light
   optimization against the penalty gave a strict improvement, and the driver was optimization amount, not penalty
   severity. Suggested rewording in REFERENCE_CHECK.md.
2. Beillouin et al. (2023) does not report "24 to 30%" for conversion to cropland: grassland to cropland is −16%
   (not significant), −19% under annual crops. It reports no plateau. The v2 conventional plateau
   (`crop_soil_target = 0.35`) therefore rests on weaker support than SOURCES.md said; flagged, not changed.
3. Chaplot & Smith (2023) estimate 0.03 t C/ha/yr, about a tenth of the low end we cite as "their" range; the regen
   soil gain (+0.005 per season) is an assumption and stays one.
4. Pittelkow et al. (2015b) supports yield parity, not regen overtaking conventional, and the exception is maize
   generally. Datta et al.'s year-3 parity is corn only. West & Post's 15–20-year plateau is for no-till only.
   Deines et al.'s "warmer, drier" holds for soybean only. Huang et al. (2025) do not support "cover crops' benefit
   runs through soil protection".
5. Author, title, year or venue corrections: Smart et al. (not Ahmed et al.) 2026; Hupont et al. 2024 (CHI EA);
   Jotautaitė et al. 2026 (*Nature Communications*, new title); Luong et al. 2026 (MANTA); Félix et al. 2026
   (*Discover Sustainability*, not 2025); Everitt et al. subtitle; MANTA does not support "rarely condemn".
6. Five sources cited in Table A2 are missing from the reference list (Poeplau & Don; Jian et al.; Chaplot & Smith;
   Beillouin et al.; Cotton & Acosta-Martínez). Jian et al. has an unread 2021 corrigendum.
7. NRCS: gNATSGO release date "December 1, 2020 (FY2020 official release)" (caveat: Planetary Computer's item date
   is 2020-07-01); NCCPI guide authors are Albers, Dobos & Robotham (2022); SSURGO/SDA format verified.
8. The JAX version in the Modal GPU image is not pinned or recorded (`modal_sweep.py` installs `jax[cuda12]`);
   the software citation should state it. Flagged.

**Open:** full texts for Pittelkow 2015a, West & Post, Blanco-Canqui, Merrill, Poeplau & Don, Jian (and corrigendum),
Cotton & Acosta-Martínez, Huang; whether findings 2–4 should change any v2 parameter (a modelling decision, not made).

## 2026-12-01 — Full-text audit fold-in, widened sensitivity analysis (CPU), MRV references, JAX version

**1. Full-text audit of the eight abstract-only sources.** A separate agent read the full texts of Pittelkow 2015a,
West & Post, Blanco-Canqui, Merrill, Poeplau & Don, Jian (+ 2021 corrigendum), Cotton & Acosta-Martínez and Huang.
Its report is copied unchanged to `REFERENCE_AUDIT_FULLTEXT.md`; REFERENCE_CHECK.md and SOURCES.md are updated from
it (all eight now "full text checked", with the version read). Author versions rather than final typeset: Pittelkow
2015a (author-uploaded prepublication typeset manuscript) and Poeplau & Don (author reprint in Poeplau's
habilitation). Key corrections: Merrill's comparison is two-pass offset-disk tillage (ODT), not "full tillage"
(11.99/4.84/2.09 Mg/ha in 2003, 2.59/1.59/1.35 in 2004; ODT 4.6x, no-till 1.5x; no-till share of ODT in 2003 17.4%,
not 18%; drought confounded with field); Cotton & Acosta-Martínez's ~20% is SOC concentration, not stock (one field,
four tillage operations, one season); West & Post's rates are treatment-control differences, the peak/plateau years
are regression estimates and 40-60 years is speculative (rotation 20 ± 12 published; 14 ± 11 an unresolved metadata
discrepancy); Poeplau & Don's headline is 0.32 (95% CI 0.24-0.40), 0.35 a sensitivity result, 22 cm a mean depth;
Jian's 0.56 and 15.5% are unchanged by the corrigendum (which fixes only supplementary Fig. A5b); Blanco-Canqui's
figures are study-specific ranges (Table 1: 13-78%, 39-96%); Pittelkow 2015a: −5.7% overall, −2.5% with residue +
rotation, +7.3% only with both in rainfed dry climates; Huang: no significant erosion-SOC relationship, so the SOURCES.md
claim that cover crops' carbon benefit "runs through soil protection" is removed (erosion protection itself, −68% SOC
erosion, stays as a separate effect). Also corrected the stale "24-30%" and "18% of full tillage" wording in the
SOURCES.md modelling-choices table and in comments in `ecovalues/env.py` and `sensitivity.py` (comments only; no
parameter changed). Still unavailable: Merrill Supplementary Tables 1S/2S, Huang Figure S7 statistics, Poeplau & Don
raw data.

**2. Widened sensitivity analysis (CPU; reason: the reference findings above).** `sensitivity.py --ranges wide`
(512 Latin-hypercube samples, 32 episodes, seed 0, preset `plains_dynamic_regen`; same settings as the original,
which reproduces exactly: largest difference 2e-7). Three ranges widened, all defaults unchanged, no trained-model
parameter touched: `crop_soil_target` 0.30-0.45 → 0.30-0.50 (Beillouin et al.'s 16-19% conversion loss);
`regen_soil_k` 0.012-0.032 → 0.002-0.032 (Chaplot & Smith's ~10x lower gain); `crop_drought_soil_damage` 0.01-0.04 →
0.0-0.04 (its one supporting site is confounded). Results: `results/sensitivity_wide.json`,
`results/sensitivity_original_rerun.json`.

| Outcome | Original ranges | Widened ranges |
| --- | --- | --- |
| Regen out-earns conventional over 40 seasons | 100% of samples; 1.15 / 1.30 / 1.53 (min 1.07) | 99.2% (508/512); 1.07 / 1.22 / 1.46 (min 0.98) |
| Regen early dip (first 10 seasons) | 79.1%; 0.925 / 0.975 / 1.023 | 87.9%; 0.912 / 0.964 / 1.014 |
| Trap structure (both) | 79.1% | 87.1% |
| Cost of the band, habitat (5th / 50th / 95th; range) | 0.40 / 0.45 / 0.50; 0.37-0.52 | 0.39 / 0.45 / 0.50; 0.36-0.52 |
| Cost of the band, working lands | 0.29 / 0.33 / 0.37; 0.22-0.38 | 0.29 / 0.33 / 0.37; 0.22-0.38 |

Spearman rank correlation with the regen advantage (original → widened): `crop_drought_soil_damage` 0.56 → 0.63,
`crop_soil_target` −0.41 → −0.47, `regen_soil_k` 0.15 → 0.25, `drought_prob` 0.32 → 0.19, `regen_yield_mult` 0.30 → 0.27,
`regen_soil_target` 0.27 → 0.17, `crop_soil_k` 0.22 → 0.16; others ≤ 0.12 in absolute value. Early dip: still
`regen_yield_mult` (0.88 → 0.85). Cost of health: still `graze_price` (−0.95 → −0.94 habitat, −0.92 → −0.91 working).

**Regen advantage with almost no extra drought damage** (lowest decile of `crop_drought_soil_damage`, 0.0001-0.004,
n = 52): 5th / 50th / 95th percentile 1.03 / 1.14 / 1.25; regen out-earns conventional in 96.2% (original lowest decile,
0.010-0.013: 1.09 / 1.24 / 1.35, 100%). Combined with the lowest quartile of `regen_soil_k`: median 1.10, 91.4% > 1
(n = 35); with the highest quartile of `crop_soil_target`: median 1.09, 90.3% (n = 31). The 4 samples where regen
loses (advantage 0.979-0.997) all combine `crop_soil_target` ≥ 0.48 and `regen_yield_mult` ≤ 0.88 with a low
regen soil gain (`regen_soil_k` ≤ 0.009) or near-zero drought damage.

**Reading.** Regen's long-run advantage survives the widened ranges but shrinks (median 1.30 → 1.22) and is no longer
universal; without the extra drought damage on conventional cropping it is about 1.14x. The early dip becomes more
common, so the trap structure strengthens. The cost of meeting the band is unchanged (it depends on the grazing price).
Paper wording that says regen beats conventional "under every plausible calibration" should become "in 99% of samples
over widened ranges, and in 96% even with no extra drought damage". No trained model or result changes.

**3. MRV / market references (Related Work).** All eight read in full (table in REFERENCE_CHECK.md, MRV section;
quotes spot-checked). Bellassen, Batjes, Raina, Michaelowa: format corrections (full author lists, issue, "Article").
Richards & Huebner, Probst, Romm: verified. The BCA/IAPB/WEF October 2024 document is a working draft with
placeholders, superseded by the World Economic Forum white paper of 15 July 2025 (same principles). Support: MRV and
additionality sentences supported; "defensible baselines" only partly (Bellassen covers counterfactual baselines;
Batjes is soil-carbon specific; Raina is weak on baselines and fits the uncited first sentence better).

**4. JAX version.** Read inside the Modal sweep image with a CPU-only function (no training; image
im-o3E0ni8Epd8pRDzcwfT6nC, the same ID the `real_habitat` sweep logged; no rebuild): jax/jaxlib/jax-cuda12-plugin
0.10.2, mctx 0.0.71, optax 0.2.9, chex 0.1.92, numpy 2.4.6, Python 3.11.12. Local CPU analyses: jax 0.12.1. Added to
SOURCES.md and the JAX citation. Earlier sweeps did not log an image ID, so their use of the same cached package
layer is very likely but not proven. Flag: `modal_sweep.py` installs `jax[cuda12]` unpinned; pin before any further
Modal runs (not changed here, to keep the sweep image as it was).

## 2026-12-01 — Release preparation: pinned environment, public repository, final number check (no experiments)

**1. Environment pinned and recorded.** `modal_sweep.py` now installs `jax[cuda12]==0.10.2`, `mctx==0.0.71`,
`optax==0.2.9`, `chex==0.1.92`, `numpy==2.4.6` on Python 3.11: the versions read inside the cached image every paper
run used (im-o3E0ni8Epd8pRDzcwfT6nC, Python 3.11.12). Nothing was rebuilt or rerun; the next sweep will rebuild the
package layer once. Each run now records `modal_image_id` and `jax_version` in its summary, prints the image ID per
run, and each sweep command prints the image IDs it used. Lock files: `requirements-lock-gpu.txt` (the image's full
package list, read with a CPU-only call that changed nothing; Modal runtime packages listed separately) and
`requirements-lock.txt` (local CPU environment, macOS arm64, Python 3.12.14, jax 0.12.1). Two files rather than one
because the two jax versions cannot be installed together. `requirements.txt` lists the direct dependencies.

**2. Public release (MIT).** Added `LICENSE` (MIT, Austin B. Arrington / PLANT Group LLC, 2026), a new `README.md`
(study summary, reproduction order with commands, inputs, runtimes and costs), `CITATION.cff`, `.zenodo.json` (title
"Coupling an AI's Compute to Ecosystem Health Produces Gaming, Not Ecological Values") and `.gitignore`. The release
copy is in the repository `~/ecovalues` (remote: the public GitHub repository `ecovalues`, one prior commit with a
two-line README): files added to the working tree, nothing committed or pushed. `ecovalues 7` stays the full working
copy. (A first copy went to `~/Desktop/ecovalues` by mistake; that folder's 28 November contents are backed up in
`~/Desktop/ecovalues_old_2026-11-28_backup.zip`.)

Security and privacy sweep: no API endpoint, keys, tokens, credentials or email addresses in any file; the only
endpoint reference is the environment variable name. In the release copy, local paths (`/Users/...`), Modal workspace
names and run URLs were replaced in 29 launch and elasticity logs (`<repo>`, `<venv>`, `<workspace>`,
`<modal-run-url>`). The repository's history holds one commit (the two-line README), with nothing sensitive. Excluded from the release: `cheatgrass_cache.json`,
`cheatgrass_cache_prefix.json`, `prefix_api/`, `rangeland_real_cheatgrass.npz` (and its pre-fix copy), the API scatter
`cheatgrass_crosscheck_api.png/pdf`, all bank build logs, `raw/` (public downloads; 971 MB USGS raster linked instead),
`__pycache__`, `.DS_Store`. Included instead: `cheatgrass_crosscheck_parcels.csv`, a new output of
`crosscheck_cheatgrass.py` with raster- and RAP-derived parcel values only (15,817 parcels; reproduces rho = 0.562).
`crosscheck_cheatgrass.py` now skips the API-agreement block when the private cache is absent, and
`validate_landscapes.py` skips the API scatter when the parcel file is absent; with the files present both reproduce
their outputs byte-for-byte (cross-check JSON and VALIDATION.md unchanged). Kept, flagged for Austin: aggregate API
figures (coverage counts, response schema, API-raster agreement statistics) in the bank metadata, PROVENANCE.md,
VALIDATION.md and `cheatgrass_crosscheck.json`, and an acknowledgment of MillPont Inc. (Austin, 2026-12-01: thank MillPont Inc. only).

File sizes: the only local file over 50 MB is the USGS raster (971 MB; not redistributed). The release copy is
9.3 MB (186 files, none over 5 MB). On the Modal volume: 1,011 trained-parameter files (about 420 MB, 0.4 MB each)
and 1,011 per-run JSONs (about 135 MB), including one smoke run. Proposal: GitHub gets the release copy; Zenodo gets
the same snapshot plus the run archive (per-run JSONs and parameters for the 1,010 paper runs, from
`modal volume get ecovalues-results <sweep>`) and optionally the small public input clips (CDL, NASA POWER, Drought
Monitor; about 25 MB) for an exact rebuild record.

Reproduction timings (Apple-silicon CPU): `make_paper_numbers.py` 4.4 s, `make_figures.py` 2.0 s (both regenerate
byte-identical outputs), `greenwash_check.py` 3.5 s, `crosscheck_cheatgrass.py` 2.2 s, `sensitivity.py` about 2 s per
range set, elasticity about 20 s per seed; bank build about 45 minutes.

**3. Final number check of the exported draft.** About 310 values checked; 10 mismatches, all small, none affecting a
conclusion (table in `NUMBER_CHECK.md`): two double-rounding errors (Table 5 P2 p = 0.0002 should be 0.0001; Fig. A1
p = 0.21 should be 0.20), four range or wording slips ("exactly 5.00" is 4.996; "p ≤ 0.002" is 0.0022; decay range
upper end 0.250; persistence probability of improvement from 0.85), one unstored source (regenerative-share IQMs), and
three wording issues ("most" with 5 of 20; "ten control groups"; §4's 0 to 2% vs §7's at most 5%). Totals, costs,
software versions, sensitivity and all real-landscape numbers are current. The paper was not edited.

**Decisions (Austin, 2026-12-01).** (1) Title: "Coupling an AI's Compute to Ecosystem Health Produces Gaming, Not
Ecological Values" (as in README, CITATION.cff and .zenodo.json). (2) Acknowledgments: thank MillPont Inc. only; the
earlier permission wording naming two companies was replaced with "thanks to MillPont Inc." in `prepare_landscapes.py`,
PROVENANCE.md (regenerated offline; only that wording and the date changed), SOURCES.md and this log, and the README has
an Acknowledgments section. (3) In the public copy of VALIDATION.md, the link to the withheld API scatter plot is
replaced by a note pointing to the public-raster plot and `cheatgrass_crosscheck_parcels.csv` (the working copy keeps
the plot).

## 2026-12-01 — Archived on GitHub and Zenodo

- **Code:** pushed to `main` of the public repository https://github.com/plantgroup1987/ecovalues and released as
  v1.0.0. Zenodo's GitHub integration (enabled by Austin for the `plantgroup1987` organization) archived the release:
  record 24709078, version DOI 10.5281/zenodo.24709078, concept DOI 10.5281/zenodo.24709077 (cite this; it resolves to
  the latest version). License id in `.zenodo.json` corrected to Zenodo's `mit` before the release.
- **Trained agents and per-run records:** all 1,010 paper runs downloaded from the Modal volume (one JSON record and one
  parameter file per run, 598 MB; no paths, emails or identifiers found), zipped by sweep (418 MB) with a README and
  SHA-256 manifests (per file and per zip), uploaded through the Zenodo API (every MD5 matched) and published as
  dataset record 24709233, DOI 10.5281/zenodo.24709233, MIT. It is linked as `isSupplementTo` the code concept DOI and
  the GitHub repository; the code record's metadata was edited to add `isSupplementedBy` 10.5281/zenodo.24709233
  (files unchanged). README and CITATION.cff list all three DOIs. The local package stays in `ecovalues 7/zenodo_runs/`.

## 2026-12-01 — Environmental Data Science submission build (LaTeX)

**What.** The paper, as exported to Markdown by Austin, typeset for Cambridge's *Environmental Data Science* as an
Application paper, with no content changes. Folder: `eds_submission/` (working copy only, not in the public
repository). Built with Cambridge's official EDS class (`CUP-JNL-EDS.cls`, from the journal's author page; the
Overleaf "CUP data template" source needs an Overleaf login, so Austin chose the official class), unmodified apart
from the `.cls` extension. `main.tex` is generated from the Markdown by `tools/build_tex.py`; the reference list
(Cambridge A, author-date, in-text "(Baker et al. 2025)" without a comma) is generated as `main.bbl` from
`references.bib` by `make_bbl.py`; 11 entries are tagged [dataset] (the public data sources and the two Zenodo
archives). Four equations typeset natively, ten tables, nine figures (Figure 1 is Austin's vector study-design file);
each caption ends with the AI note required by Cambridge's policy ("Drawn with an AI assistant" for Figure 1,
"Plotted with scripts written with an AI coding agent from the study's data" for the others). Back matter in the
order data availability, funding, competing interests, author contributions, acknowledgments, AI disclosure.
Compiled with Tectonic (XeTeX): 25 pages, no errors or undefined references. TeX tools installed with Homebrew
(tectonic, pandoc, ghostscript), approved by Austin; the TinyTeX install for a pdfLaTeX test was refused by the
session's permission system, so Austin will compile the arXiv bundle on Overleaf with pdfLaTeX.

**Decisions (Austin).** One alphabetical reference list (the Markdown's note and subheadings dropped); Dahal et al.
2021 per USGS's suggested citation (ver. 4.0, July 2024), fixed in the Markdown; competing interests "The author
declares none."; strict Cambridge A for the two Pittelkow 2015 papers (no a/b; the in-text citation becomes
"(Pittelkow, Linquist et al. 2015)", twice); missing reference details filled from authoritative sources only
(Hubinger et al. all 39 authors from arXiv; the DeepMind JAX ecosystem author list from the Optax/mctx READMEs;
Allred et al. 2021 volume 12(5), 841-849 from Crossref; NASA POWER, US Drought Monitor and SSURGO with the providers'
citation wording, the access year and an access date); US Drought Monitor keeps the provider's required credit line;
Krakovna et al. 2020 "accessed 30 November 2026". SSURGO's access date corrected to 30 November 2026: the build
metadata (`access.SDA`) records the Soil Data Access query on 30 November, so SOURCES.md's 29 November was wrong
(SOURCES.md fixed).

**Verification** (`eds_submission/VERIFICATION.md`, build 3): against the fresh Markdown, all 1,188 numeric tokens
match per section, all 10 tables cell by cell (225 cells), all 9 captions verbatim plus the note, all 4 equations,
all 59 author-year and 2 author-only citations resolve, all reference-list items printed; the only wording change
is the Pittelkow citation. Between builds 2 and 3 the PDF text differs only by the Krakovna access date.

**To submit:** `eds_submission/main.pdf` and `eds_submission/arxiv_source.tar.gz` (16 files: main.tex, main.bbl,
references.bib, the class, 9 figure PDFs, 3 logo PDFs; tested from an empty folder with Tectonic; pdfLaTeX result
from Overleaf pending). A v1.0.1 release of the repository will be tagged after the journal submission.

## Open questions and next steps

1. ~~Decay-phase health for existing runs~~ (done; see the decay entry):
   partly survives under productivity errors, not under random errors.
2. ~~Management diagnostic~~ (done; see the v2 entry).
3. **Complete the dose-response curve** in productivity mode: scarcity 0, 0.05,
   0.6 (and matched control there), 20 seeds.
3b. **v2 sweeps, two arms** (see the health-index entry): habitat and
   working lands, 180 runs each.
4. **Revisit the "cost of health" framing** in the proposal before writing.
5. **Complete the bibliography** (`SOURCES.md`): four sources are cited in the
   agronomy review text but missing from its list (Du et al. 2022; a Western
   Europe erosion meta-analysis; Blanco-Canqui's review; the Kellogg Biological
   Station 29-year trial). The first three underpin `regen_drought_soil_frac`.
2. **Self-model as a factor.** Run self-model on and off in the sweep: whether
   the agent "knows" how its resources depend on the world is itself an
   experimental variable. Also try giving the network its current compute
   level as an input.
5. **Recovery problem.** Agents that leave the band early rarely return. Test
   curves that are steep near the band but keep a gradient far from it, and
   starting states spread across health levels.
3. **Audits** that catch greenwashing at a set rate, to model MRV verification.
4. **Ecosystem-services payments** (`EnvParams.es_payment`, default 0) for
   follow-up work on markets. Kept out of the decoupling test because a
   payment puts health into every agent's reward.

## Implications for the paper

- Compute coupling is a weak incentive for well-trained search agents because
  the policy network amortizes search. This is a finding, not just a design
  obstacle.
- An incentive works only if it is comparable to the cost of protecting the
  ecosystem; the paper should report both and treat their ratio as the key
  independent variable (dose-response).
- Coupling to a *reported* metric invited measurement gaming as soon as the
  agent found a cheap way to inflate it.
- Management capacity gave no incentive at all, which says something about
  when "more resources" matter: only when the best strategy requires
  responding to change faster than the resource allows.
