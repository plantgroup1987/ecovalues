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
highest matched-random seed at 0.3 reached 4.92. Report results at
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
