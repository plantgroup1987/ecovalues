# Number check of the exported draft (2026-12-01)

Draft: "Coupling an AI's Compute to Ecosystem Health Produces Gaming, Not Values" (PDF exported 2026-12-01, 44 pages).
About 310 quantitative values were checked against `results/paper_numbers.json`/`.md`, `results/real_habitat/`,
`results/real_landscapes/` (VALIDATION, PROVENANCE, cheatgrass_crosscheck.json), the sensitivity JSONs, captions,
RESEARCH_LOG.md and the model code. About 300 match after the rounding shown; none is untraced. The paper was not
edited. Key values below were re-verified directly (Fisher test, trend test, maximum greenwash).

| Location | Paper value | Source value | Source | Note |
| --- | --- | --- | --- | --- |
| §6.6, Table 5, P2 row (p. 22) | Fixed 4 11/20 (p = 0.0002) | p = 0.000145 | `real_landscapes.P2.never_max.fisher_p["fixed 4 vs never"]` | Rounded twice (1.5e-04 → 0.0002). Should be p = 0.0001 (or 0.00015). |
| Fig. A1 caption (p. 35) | trend z = 1.27 (p = 0.21) | p = 0.2049 | `gaming_working.coupled_trend_by_cutoff["4"]` | Rounded twice (0.205 → 0.21). §6.1 correctly says 0.20. |
| Table 3 caption (p. 10) | a direct seed at exactly 5.00 (s = 0.1) | 4.996 | `gaming_habitat.by_setting[2].gamers.direct.max_greenwash` | "5.00" is fine after rounding; "exactly" is not. |
| Table 3 caption (p. 10) | p ≤ 0.002 for every comparison | largest p = 0.0022 (never, cutoff 4, s = 0.3) | `gaming_habitat.robustness[4].fisher_p` | Use p ≤ 0.0022 or p < 0.003. |
| §6.3 (p. 19) | indistinguishable from direct and never agents (0.243 to 0.249) | direct at s = 0.2: 0.2496 | `main_v2_habitat[3].conditions.direct.decay_health_end.iqm` | Upper end 0.250. |
| §6.3 (p. 19) | probability of improvement over never 0.86 to 0.96 | persistence 0.85 to 0.96; transfer 0.86 to 0.96 | `main_v2_habitat[*].probability_of_improvement` | §6.2 itself says 0.85 to 0.96 for persistence. |
| §6.4 (p. 19) | regenerative share 0.42 to 0.48 versus 0.45 to 0.48 | means: coupled 0.42 to 0.46, never 0.45 to 0.48; IQMs (not stored): coupled 0.42 to 0.48 | `paper_numbers.md`, "Land use, v2_working" | The paper's range matches unstored IQMs; Fig. 6 and the table use means. |
| §8 (p. 25) | "most coupled agents ... (12 of 20 synthetic; 5 of 20 real)" | 5/20 = 25% | `real_landscapes.P1` | "Most" is false for real landscapes. |
| Appendix, Compute (p. 34) | land-use shares for ten control groups | the ten groups include two coupled groups | `paper_numbers.json` flags | "ten condition groups". |
| §4 vs §7 (pp. 6, 23) | §4: 0 to 2% from 8x compute (Section 7); §7: at most 5% with environment changes | +0.1% base, +1.9% rebalanced, +5.3% all levers | RESEARCH_LOG.md | §4 cites §7 for a range §7 widens. |

Minor (not number errors): the appendix says "L4 and A10 GPUs" (0.4 GPU-hours ran on A10G); "0.42 versus 0.47 in
seasons 0 to 9" comes from one network pair (seed 1, 300 iterations); §3 says health is averaged over undeveloped
parcels, but the code divides by all parcels with developed parcels counting as zero.

Not out of date: run total (1,010), cost (~$38), software versions, sensitivity (original and widened), and every
real-landscape number (P1 raw and Holm p-values, P2, P3, elasticity, greenwash check, rho = 0.56 with n = 15,817).
