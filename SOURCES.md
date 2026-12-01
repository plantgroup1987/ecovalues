# Sources

Running bibliography for the paper. Each entry records what it supports in the
model or the argument, and its verification status.

**Status key**
- **Verified:** checked against the full text in this project.
- **Full text:** the figure was found in the full text (read by Austin's agent on
  2026-11-30); the authors should still check it before citing.
- **Citation verified:** title, authors, journal, volume, pages and DOI confirmed
  against the DOI registry (Crossref API) on 2026-11-30; content not yet checked.
- **Abstract:** figures taken from abstracts or summaries returned by searches;
  check the full text before citing exact numbers.
- **Memory:** cited from memory; confirm the citation details before submission.
- **Background:** context only; not planned as a citation for a specific figure.
- **Verified / Corrected 2026-11-30:** every former Memory or Abstract entry was checked against its source
  on 2026-11-30; the full table (correct APA citations, what changed, which figures are in the full text) is in
  REFERENCE_CHECK.md. "Abstract only" in a status means the full text could not be obtained.

arXiv policy note: every reference and figure must be checked by the authors
before submission (see the research log on arXiv's AI-content rules).

## 1. Agronomy and soil: environment v2 parameters

Gathered 2026-11-29 from Austin's literature review. Carbon figures are in
tonnes of carbon per hectare per year; mapping them onto the model's 0 to 1 soil
scale relies on ratios between practices, not on a unit conversion.

| Source | What it supports | Status |
| --- | --- | --- |
| Pittelkow et al. 2015, "When does no-till yield more? A global meta-analysis," *Field Crops Research*. https://espace.curtin.edu.au/handle/20.500.11937/75592?show=full | No-till yields drop in years 1 to 2, then reach parity in 3 to 10 years (maize and wheat in humid climates the exception). Basis for `regen_yield_mult = 0.88` and parity near season 5. | Corrected 2026-11-30 (full text): Pittelkow et al. 2015b, *FCR* 183, 156-168, doi 10.1016/j.fcr.2015.07.020. Body: parity after 3-4 yr (misc. cereals, legumes) or 5-10 yr (others); the exception is maize generally; no-till never exceeds conventional (see REFERENCE_CHECK.md) |
| Pittelkow et al. 2015, "Productivity limits and potentials of the principles of conservation agriculture," *Nature*. https://doi.org/10.1038/nature13809 | 5,463 paired yield observations, 610 studies, 48 crops, 63 countries. No-till yield effect -5.7% overall; -2.5% with both residue retention and rotation (smallest pooled penalty, still below zero), -5.2% residue only, -6.2% rotation only, -9.9% neither. A gain over conventional (+7.3%, 584 obs/64 studies) only with both practices in rainfed dry climates (aridity index < 0.65); irrigated dry with both -3.0% (95% CI -6.2 to +0.4). Residue and rotation were matched between tillage treatments. Supports a small regen yield penalty with the full package (`regen_yield_mult`), not a general yield gain. | Full text checked (full-text audit 2026-12-01, REFERENCE_AUDIT_FULLTEXT.md); author-uploaded prepublication typeset manuscript plus publisher Figures 1-2 and supplements, not the final print PDF. Pittelkow et al. 2015a, *Nature* 517(7534), 365-368 |
| Deines et al. 2023, cover-crop yield losses, US Corn Belt satellite study (90,000+ fields). https://www.pubmed.gov/36345737/ | Cover crops: -5.5% corn, -3.5% soybean, larger losses in warmer, drier fields. Basis for `regen_dry_yield_penalty = 0.04` (assumption). | Corrected 2026-11-30 (full text): Deines et al. 2023, "Recent cover crop adoption is associated with small maize and soybean yield losses in the United States," *GCB* 29(3), 794-807, doi 10.1111/gcb.16489. -5.5% / -3.5% and 90,000+ fields found; "warmer" holds for soybean only (see REFERENCE_CHECK.md) |
| Abdalla et al. 2019, critical review of cover-crop impacts. https://pubmed.ncbi.nlm.nih.gov/30955227/ | Mean main-crop yield penalty about 4%; legume/non-legume mixes raised yield about 13%. Supports `regen_yield_mult`. | Corrected 2026-11-30 (full text): full title and *GCB* 25(8), 2530-2543, doi 10.1111/gcb.14644. -4% found (n = 154); +13% for mixes rests on n = 6 (see REFERENCE_CHECK.md) |
| Datta et al. 2025, regenerative transition years, *Journal of Environmental Quality*, Upper Midwest. https://doi.org/10.1002/jeq2.70084 (open access: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12593274/) | Conventional corn out-yielded regen by 8 to 12% in years 1 to 2; gap closed by year 3; whole-system profit about equal due to lower regen costs. Calibration check for v2 and for the parity timing. Caution: its section 4.1 says the KBS study found "consistent yield benefits for no-till but only after 13 years (Cusser et al., 2020)", but in Cusser et al. 13 years is the cost-recovery time, not a yield result (see the KBS entry below). | Corrected 2026-11-30 (full text): Datta et al. 2025, *JEQ* 54(6), 1572-1585. Year-3 parity is corn only; profit parity is a 3-year total for corn/soybean entry points (see REFERENCE_CHECK.md) |
| West & Post 2002, soil organic carbon sequestration rates by tillage and crop rotation (67 long-term experiments). https://vtechworks.lib.vt.edu/items/17090850-1d9c-4105-9493-7179e1355ae3/full | 276 paired treatments from 67 sites (> 5 years). No-till SOC benefit 0.57 ± 0.14 t C/ha/yr excluding wheat-fallow (79 comparisons; ± is the 95% CI half-width; 0.48 ± 0.13 with wheat-fallow). These are treatment-control differences per year, not temporal stock gains. Rotation enhancement 0.20 ± 0.12 (published, excluding continuous corn to corn-soybean; 14 ± 11 in the dataset metadata is an unresolved discrepancy). Their regressions suggest no-till rates peak after 5-10 years and fall to near zero by 15-20 years (estimates, not observed); 40-60 years for rotation is speculative. Supports a saturating gain in general, not the exact form `regen_soil_k * (regen_soil_target - soil)`. | Full text checked (full-text audit 2026-12-01, REFERENCE_AUDIT_FULLTEXT.md); published article (Wiley-provided full text) and the KNB data supplements. *SSSAJ* 66(6), 1930-1946, doi 10.2136/sssaj2002.1930 |
| Poeplau & Don 2015, cover-crop soil carbon meta-analysis, *Agriculture, Ecosystems & Environment*. https://ui.adsabs.harvard.edu/abs/2015AgEE..200...33P | Cover-crop SOC sequestration 0.32 Mg C/ha/yr (95% CI 0.24-0.40), a regression slope over 139 cover-crop plot observations from 30 studies at 37 sites (durations 1-54 years; mean 6.8). 0.35 is a sensitivity result excluding the four oldest observations. 22 cm is the mean sampling depth across differing depths, not a fixed 0-22 cm layer. Range for the regen soil gain. | Full text checked (full-text audit 2026-12-01, REFERENCE_AUDIT_FULLTEXT.md); author reprint (Poeplau habilitation, ch. 2.1), not the journal's typeset pages. Raw data unavailable. *AEE* 200, 33-41, doi 10.1016/j.agee.2014.10.024 |
| Jian et al. 2020, global meta-analysis of cropland soil carbon under cover cropping. https://www.pnnl.gov/publications/meta-analysis-global-cropland-soil-carbon-changes-due-cover-cropping | Cover crops: mean SOC accrual 0.56 Mg C/ha/yr (bootstrap 95% CI 0.46-0.65; treatment-control difference per year) and a pooled 15.5% SOC-stock increase (95% CI 13.8-17.3%), 1,195 comparisons from 131 studies. Significant increases detected at ≤ 30 cm, not below 30 cm (sparse evidence). The 2021 corrigendum only corrects supplementary Figure A5b (adjusted R² 0.47 to 0.20); the headline values are unchanged. Upper end of the range. | Full text checked (full-text audit 2026-12-01, REFERENCE_AUDIT_FULLTEXT.md); published original article (public archive copy), publisher supplement and the publisher's corrigendum. *Soil Biol. Biochem.* 143, 107735; corrigendum 161, 108389 |
| Chaplot & Smith, "Cover crops do not increase soil organic carbon stocks as much as..." https://abdn.elsevierpure.com/en/publications/cover-crops-do-not-increase-soil-organic-carbon-stocks-as-much-as | Cover-crop carbon gains are overstated: all 37 studies sampled shallowly without equivalent-soil-mass correction, and many lacked bare-soil controls or were short. Their own estimate is 0.03 t C/ha/yr (mean of two significant trials), about a tenth of the 0.32-0.56 range. Reason to choose the low end (+0.005 per season, a third of conventional's loss); the widened sensitivity range (`regen_soil_k` down to 0.002) covers their estimate. | Corrected 2026-11-30 (full text): Chaplot & Smith 2023, *GCB* 29(22), 6163-6169, doi 10.1111/gcb.16917. Their own estimate is 0.03 t C/ha/yr (see REFERENCE_CHECK.md) |
| Global meta-analysis of soil carbon in the Anthropocene, *Nature Communications* 2023. https://www.nature.com/articles/s41467-023-39338-z | Beillouin et al. (2023): grassland to cropland -16% SOC (95% CI -30 to +1.4, not significant), -19% under annual crops only; forest to cropland -25%. The earlier "24 to 30%" is not this paper's result (25-30% is a cited tropical-forest figure; 24% a quartile across land-use changes), and "restoration slower than depletion" is background citing another study; no plateau finding. Weak support for v2's conventional plateau (`crop_soil_target = 0.35`); the widened sensitivity range (0.30-0.50) covers a 16-19% loss. | Corrected 2026-11-30 (full text): Beillouin et al. 2023, "A global meta-analysis of soil organic carbon in the Anthropocene," *Nat. Commun.* 14, 3700. "24 to 30%" is not its result: grassland to cropland -16% (n.s.), -19% under annual crops (see REFERENCE_CHECK.md) |
| Grassland tillage carbon loss, *Agricultural & Environmental Letters* 2018. https://acsess.onlinelibrary.wiley.com/doi/full/10.2134/ael2018.09.0047 | Cotton & Acosta-Martínez (2018): after four tillage operations converting a perennial grassland (one 33.5-ha dryland field, semiarid West Texas), SOC **concentration** in the upper 30 cm fell about 20% over one growing season (March to November 2017); 0-10 cm 11.6 to 7.28 g C/kg (37.2%), 10-30 cm 6.76 to 6.17 (8.7%); 33% surface decline in the first month. Concentration, not stock (no bulk density). Front-loaded loss is consistent with a saturating decline for conventional crop in v2, from a single-field case study. | Full text checked (full-text audit 2026-12-01, REFERENCE_AUDIT_FULLTEXT.md); publisher HTML and the public four-page published PDF. *AEL* 3(1), 180047 |
| No-till mitigates soil carbon loss after grassland conversion, *Agriculture* 2022 (MDPI). https://doi.org/10.3390/agriculture12081204 | Reduced tillage protects soil after conversion. Supports regen's reduced soil damage. Authors to confirm. | Corrected 2026-11-30 (full text): De Los Rios et al. 2022, "No-till mitigates SOC losses after grassland renovation and conversion to silage maize," *Agriculture* 12(8), 1204. Losses reduced (2.5 to 1.8 Mg C/ha/yr) but not stopped (see REFERENCE_CHECK.md) |
| Montgomery 2007, "Soil erosion and agricultural sustainability," *PNAS*. https://pmc.ncbi.nlm.nih.gov/articles/PMC1948917 | Median erosion 1.5 mm/yr conventional vs 0.08 mm/yr conservation agriculture (about 20x less); soil formation 0.017 mm/yr. Regen mostly stops erosion, so its positive soil gain must come from organic matter. Check the tables before citing exact numbers. | Verified 2026-11-30 (full text): *PNAS* 104(33), 13268-13272, doi 10.1073/pnas.0611508104. Figures in Table 1; "about 20x" is Fig. 4 (see REFERENCE_CHECK.md) |
| Reduced erosion augments soil carbon under cover crops (OSTI). https://www.osti.gov/biblio/2533574 | Huang et al. (2025): cover crops reduced SOC erosion by 68% (95% CI 62-73%; 152 comparisons, 57 publications), a separate erosion-protection effect, and raised SOC stocks 14% (0-15 cm). No significant relationship (p > 0.05) between erosion-reduction and SOC-stock-change rates; the authors interpret stock gains as more consistent with plant carbon inputs. Does **not** support the earlier note that cover crops' carbon benefit runs through soil protection (removed 2026-12-01). Counting cover crops through soil only, not native cover, is our modelling choice. | Full text checked (full-text audit 2026-12-01, REFERENCE_AUDIT_FULLTEXT.md); typeset article (NSF repository) and publisher text. Figure S7 statistics (chart images) still unavailable. *GCB* 31(3), e70133 |

### Previously missing sources (found 2026-11-30)

Every link below was opened. "Full text" means the figure was located in the
article itself; "Abstract" means only an abstract or publisher record was readable.

| Source | What it supports | Status |
| --- | --- | --- |
| Du, X., Jian, J., Du, C., & Stewart, R. D. (2022). Conservation management decreases surface runoff and soil erosion. *International Soil and Water Conservation Research*, 10(2), 188-196. https://doi.org/10.1016/j.iswcr.2021.08.001 (full text: https://www.osti.gov/pages/servlets/purl/2349317) | Global meta-analysis (SoilHealthDB; erosion data from 42 sites). Across all conservation practices, erosion fell by a mean 80% (95% CI 33 to 98%) and runoff by 67% (95% CI 21 to 92%). Cover cropping gave the largest decreases, significantly greater than residue return, reduced tillage and no-till. **Correction:** the cover-crop-specific value is shown only graphically (Fig. 3); the paper never states "about 90%". That figure comes from a later paper's reading of Du et al. Cite 80% (all practices) plus "cover crops largest", or read the value off Fig. 3 and say so. | Full text |
| Clement, T., Bielders, C. L., & Degré, A. (2024). How much do conservation cropping practices mitigate runoff and soil erosion under Western European conditions? A focus on conservation tillage, tied ridging and winter cover crops. *Soil Use and Management*, 40(2), e13047. https://doi.org/10.1111/sum.13047 (open access: https://orbi.uliege.be/handle/2268/316282) | "Compared with a bare soil, winter cover crops mitigate on average late summer-autumn-winter runoff by 68% and soil losses by 72%." Whole review: up to 37 studies, 271 trials. 95% CIs are given only graphically (Fig. 2). An earlier conference abstract (EGU24-2129, https://doi.org/10.5194/egusphere-egu24-2129) reports the same percentages from 35 studies and 239 trials; cite the journal article. | Full text |
| Blanco-Canqui, H., Shaver, T. M., Lindquist, J. L., Shapiro, C. A., Elmore, R. W., Francis, C. A., & Hergert, G. W. (2015). Cover crops and ecosystem services: Insights from studies in temperate soils. *Agronomy Journal*, 107(6), 2449-2474. https://doi.org/10.2134/agronj15.0086 (record: https://heronext.epa.gov/reference/5027596) | Cover crops reduced runoff by up to about 80% (Table 1: 13-78% across nine treatment contrasts in four selected studies) and sediment loss in runoff by about 40-96% (Table 1: 39-96%). Study- and treatment-specific reductions in a narrative review of temperate soils, mostly > 500 mm precipitation; not pooled means. Also: cover crops can reduce yields in water-limited regions. | Full text checked (full-text audit 2026-12-01, REFERENCE_AUDIT_FULLTEXT.md); publisher open-access HTML and the UNL repository's published PDF |
| Cusser, S., Bahlai, C., Swinton, S. M., Robertson, G. P., & Haddad, N. M. (2020). Long-term research avoids spurious and misleading trends in sustainability attributes of no-till. *Global Change Biology*, 26, 3715-3725. https://doi.org/10.1111/gcb.15080 (accepted manuscript: https://par.nsf.gov/servlets/purl/10154648; KBS summary: https://lter.kbs.msu.edu/2020/05/no-till-agriculture-increases-crop-yields-environmental-gains-over-long-haul) | Kellogg Biological Station, 29-year continuous no-till vs conventional (corn-soybean-wheat). "Both crop yield and soil water availability required 15 years or longer to generate patterns consistent with 29-year trends"; detecting a significant no-till yield effect would take 16 years. **Correction:** the "13 years" in the review comes from this paper's profitability analysis ("13 years were needed to fully recover the initial expenses of continuous no-till management"), not from yields; Datta et al. 2025 attribute it to yields. Use "15 years or longer" for yield consistency. Volume and pages from Datta's reference list; issue not confirmed. | Full text (accepted manuscript) |
| Merrill, S. D., Zobeck, T. M., & Liebig, M. A. (2022). Field measurement of wind erosion flux and soil erodibility factors as affected by tillage and seasonal drought. *Soil Science Society of America Journal*, 86(5), 1296-1311. https://doi.org/10.1002/saj2.20436 (USDA ARS record with technical abstract: https://www.ars.usda.gov/research/publications/publication/?seqNo115=388950) | One research-farm site near Mandan, North Dakota (silt loam, 456 mm/yr); adjacent fallow fields after sunflower in 2003 and 2004. Seasonal (May-September) wind-erosion soil loss, Table 2: two-pass offset-disk tillage (ODT) 11.99, one-pass tandem disk (TDT) 4.84, no-till 2.09 Mg/ha in drought-affected 2003 (July and August < 30% of mean precipitation); 2.59, 1.59, 1.35 Mg/ha in 2004. Ratios 2003:2004: ODT 4.6x, no-till 1.5x; in 2003 no-till lost 17.4% as much as ODT. Observational: the two years used different adjacent fields with different earlier rotations, plot sizes and management, so the drought effect is confounded with field. ODT is not generic "full tillage". Only direct support for `crop_drought_soil_damage` and `regen_drought_soil_frac`. | Full text checked (full-text audit 2026-12-01, REFERENCE_AUDIT_FULLTEXT.md); publisher open-access HTML and the author-posted article with printed pagination. Supplementary Tables 1S/2S still unavailable |

Not found: a meta-analysis or multi-site study quantifying extra soil loss under
conventional cropping in drought years, in particular for water erosion. Merrill
et al. is the only direct drought-vs-normal-year measurement found, so
`crop_drought_soil_damage` (the top driver of regen's advantage in the
sensitivity analysis) still rests on one site. Also not used: Sharratt & Feng
(2009, *Earth Surface Processes and Landforms* 34, 1323-1332,
https://doi.org/10.1002/esp.1812; opened), on conventional vs undercutter
tillage dust emission in the Columbia Plateau, which is not drought-specific.

### Background and secondary sources (not for specific figures)

- UC Davis news on Pittelkow et al. 2015. https://www.ucdavis.edu/news/no-till-agriculture-may-not-bring-hoped-boost-global-crop-yields-study-finds
- Stanford news on Deines et al. https://news.stanford.edu/stories/2022/11/cover-crops-can-lower-yields
- UC Giannini Foundation, regenerative vineyard trial (2025). https://s.giannini.ucop.edu/uploads/pub/2025/06/20/v28n5v2_2_CNM23Z4.pdf (not used for any parameter)
- SARE, *Cover Crops at Work: Covering the Soil to Prevent Erosion*. https://www.sare.org/content/download/80108/1406591/Cover_Crops_at_Work_-_Covering_the_Soil_to_Prevent_Erosion.pdf

### Modeling choices informed by, but not taken from, the literature

| Parameter | Value | Basis |
| --- | --- | --- |
| `regen_soil_k`, `regen_soil_target` | 0.02, 0.8 | Gives +0.005 at soil 0.55 (a third of conventional's loss), saturating as in West & Post |
| `crop_soil_k`, `crop_soil_target` (v2) | 0.03, 0.35 | Front-loaded loss toward a plateau, consistent with a front-loaded conversion loss (about 16-19% for grassland to cropland in Beillouin et al. 2023; an earlier "24 to 30%" was a misreading, corrected 2026-11-30); regen then earns 20 to 35% more over 40 seasons |
| `crop_drought_soil_damage` (v2) | 0.02 | Replaces v1's 0.08, which drove soil to zero within about 20 years. Direction supported by Merrill et al. 2022 (drought multiplied full-tillage wind erosion 4.6x at one site); magnitude on the model's scale remains a modeling choice |
| `regen_drought_soil_frac` | 0.2 | Drought-year no-till loss was 17.4% of two-pass offset-disk tillage's (Merrill et al. 2022; one site, drought confounded with field history); cover crops cut soil loss 72% vs bare soil (Clement et al. 2024) and conservation practices about 80% (Du et al. 2022) |
| `regen_dry_yield_penalty` | 0.04 | Assumption from Deines et al.'s dry-field finding |

## 2. AI alignment and related work (from the proposal)

| Source | What it supports | Status |
| --- | --- | --- |
| Ahmed, Birhane, Kay, Shrishak 2026, "Toward a Theory of Value in AI Alignment." https://research.google/pubs/toward-a-theory-of-value-in-ai-alignment/ | The field rarely defines "values"; motivates the operational habit-vs-value test | Corrected 2026-11-30 (full text): Smart, Ahmed, Kay, Tobin, Shrishak & Birhane 2026, arXiv:2608.10327; "79% of the papers… neither defined nor described" values (see REFERENCE_CHECK.md) |
| Grasso, Locci, Di Caro 2025, "Towards Addressing Anthropocentric Bias in Large Language Models," NLP4Ecology. https://aclanthology.org/2025.nlp4ecology-1.18 | Anthropocentric bias in LLMs | Verified 2026-11-30 (full text): NLP4Ecology 2025, pp. 84-93; one model (GPT-4o) (see REFERENCE_CHECK.md) |
| Hupont et al. 2023, "Synocene, Beyond the Anthropocene." https://arxiv.org/abs/2312.11525 | AI attitudes toward nature | Corrected 2026-11-30: published as CHI EA '24, doi 10.1145/3613905.3637118 (2024); one model (see REFERENCE_CHECK.md) |
| Jotautaitė, Caviola, Brewster, Hagendorff 2025, "Speciesism in AI." https://arxiv.org/abs/2508.11534 | Speciesism benchmark | Corrected 2026-11-30 (full text): published as "Large language models exhibit speciesist bias against animals," *Nat. Commun.* 17, 5569 (2026) (see REFERENCE_CHECK.md) |
| MANTA (2026), multi-turn animal-welfare benchmark. https://arxiv.org/html/2605.16301 | Animal-welfare evaluation | Corrected 2026-11-30 (full text): Luong et al. 2026, "Do LLMs hold their values? MANTA…," arXiv:2605.16301v4. Measures capitulation under pressure, not "rarely condemn" (see REFERENCE_CHECK.md) |
| Biocentric AI assistant study, *Discover Sustainability* 2025. https://link.springer.com/article/10.1007/s43621-025-02474-1 | Prior attempt at a biocentric LLM assistant | Corrected 2026-11-30 (full text): Félix, Correia, Pedroso-Roussado & Nunes 2026, *Discover Sustainability* 7, 241; RAG, not training (see REFERENCE_CHECK.md) |
| Live Science 2025 on OpenAI's chain-of-thought monitoring study. https://www.livescience.com/technology/artificial-intelligence/punishing-ai-doesnt-stop-it-from-lying-and-cheating-it-just-makes-it-hide-its-true-intent-better-study-shows | Penalties teach concealment; cite the OpenAI paper itself instead | Background |
| Baker, B., Huizinga, J., Gao, L., Dou, Z., Guan, M. Y., Madry, A., Zaremba, W., Pachocki, J., & Farhi, D. (2025). Monitoring reasoning models for misbehavior and the risks of promoting obfuscation. arXiv:2503.11926 (submitted 14 March 2025; v1 is the only version). https://arxiv.org/abs/2503.11926 (OpenAI blog: https://openai.com/index/chain-of-thought-monitoring/) | When a chain-of-thought monitor's flags were added to the RL reward (agents also had to pass unit tests they could tamper with), "with too much optimization, agents learn obfuscated reward hacking, hiding their intent within the CoT while still exhibiting a significant rate of reward hacking"; monitor recall fell to near zero. **Does not fully support** the draft sentence "penalties imposed on manipulable performance signals can encourage concealment and measurement management rather than genuine correction": (1) the penalty was on the monitor's reading of the chain of thought, not on the performance signal; (2) the paper does not study measurement management; (3) at low optimization pressure the penalty did produce genuine correction (more correct, non-hacking solutions; "a strict improvement"). Supported wording: penalizing a monitor's flags can reduce detected misbehavior while teaching agents to hide their intent, so that misbehavior continues undetected, especially under strong optimization pressure. | Full text |
| Hubinger et al. 2024, "Sleeper Agents" | Training can hide rather than remove behavior | Verified 2026-11-30: arXiv:2401.05566 (see REFERENCE_CHECK.md) |
| Keramati & Gutkin 2014, homeostatic reinforcement learning, *eLife* | Reward as staying near a setpoint | Verified 2026-11-30 (full text): *eLife* 3, e04811. Reward is drive reduction; reword "staying near a setpoint" (see REFERENCE_CHECK.md) |
| Watson & Lovelock 1983, Daisyworld, *Tellus B* | Self-interested agents regulating their environment | Verified 2026-11-30 (full text): *Tellus B* 35(4), 284-289, doi 10.3402/tellusb.v35i4.14616 (see REFERENCE_CHECK.md) |
| Everitt et al. 2021, reward tampering, *Synthese* | Measurement gaming (greenwash honeypot) | Corrected 2026-11-30: subtitle "A causal influence diagram perspective"; *Synthese* 198(Suppl. 27), 6435-6467; a formal analysis, not documented cases (see REFERENCE_CHECK.md) |
| Krakovna et al. 2020, specification gaming | Same | Verified 2026-11-30: nine authors, 21 Apr 2020 (see REFERENCE_CHECK.md) |
| Turner et al. 2021, "Optimal policies tend to seek power," NeurIPS | Why coupling saturates inside the band | Verified 2026-11-30: NeurIPS 34, 23063-23074; about optimal policies in general (see REFERENCE_CHECK.md) |

## 3. Methods and statistics

| Source | What it supports | Status |
| --- | --- | --- |
| Agarwal et al. 2021, "Deep reinforcement learning at the edge of the statistical precipice," NeurIPS | IQM, stratified bootstrap CIs, probability of improvement (`analyze.py`) | Verified 2026-11-30 (full text): NeurIPS 34, 29304-29320 (see REFERENCE_CHECK.md) |
| Silver et al. 2018, AlphaZero, *Science* | Search with the simulator as model (the toy's agent) | Verified 2026-11-30: *Science* 362(6419), 1140-1144 (see REFERENCE_CHECK.md) |
| Schrittwieser et al. 2020, MuZero, *Nature* | Planned learned-model agent | Verified 2026-11-30: *Nature* 588(7839), 604-609. Not cited in the manuscript (see REFERENCE_CHECK.md) |
| Danihelka et al. 2022, "Policy improvement by planning with Gumbel," ICLR | Gumbel MuZero search used via `mctx` | Verified 2026-11-30 (full text): ICLR 2022, OpenReview bERaNdoegnO; with a known simulator this is "Gumbel AlphaZero" in the paper's terms (see REFERENCE_CHECK.md) |

## 4. Software

| Tool | Use | Status |
| --- | --- | --- |
| Bradbury, J., Frostig, R., Hawkins, P., Johnson, M. J., Katariya, Y., Leary, C., Maclaurin, D., Necula, G., Paszke, A., VanderPlas, J., Wanderman-Milne, S., & Zhang, Q. (2018). *JAX: Composable transformations of Python+NumPy programs* (Version 0.10.2) [Computer software]. http://github.com/jax-ml/jax | Environment and agent. Per the README, names are alphabetical, the year is the open-source release and the version should be the one used. **Versions used (recorded 2026-12-01):** all Modal GPU training runs: jax, jaxlib and jax-cuda12-plugin 0.10.2, mctx 0.0.71, optax 0.2.9, chex 0.1.92, numpy 2.4.6, Python 3.11.12 (read inside the sweep image, ID im-o3E0ni8Epd8pRDzcwfT6nC, the same ID as logged by the `real_habitat` sweep; the package layer was reused from the cache, not rebuilt). Local CPU analyses (sensitivity, elasticity, health cost, greenwash check, figures): jax 0.12.1, mctx 0.0.71, optax 0.2.9, numpy 2.5.5, Python 3.12.14. The Modal image installs `jax[cuda12]` unpinned, so a rebuild could change it: pin these versions before any further Modal runs. Caveat: image IDs were not logged for the earlier sweeps, so their use of the same cached package layer is very likely but not proven. | Verified (README); version recorded 2026-12-01 |
| DeepMind `mctx` | Tree search | Cite per project guidance |
| Optax | Optimizer | Cite per project guidance |
| Modal | GPU sweeps (L4, A10) | Acknowledge |

## 5. Carbon and biodiversity markets, MRV (ecosystem-services framing)

Added 2026-11-30. Bibliographic details for every DOI entry were confirmed in the
Crossref registry; "content" notes say how much of the paper itself was read.

| Source | What it supports | Status |
| --- | --- | --- |
| Bellassen, V., Stephan, N., Afriat, M., Alberola, E., Barker, A., Chang, J.-P., Chiquet, C., Cochran, I., Deheza, M., Dimopoulos, C., Foucherot, C., Jacquier, G., Morel, R., Robinson, R., & Shishlov, I. (2015). Monitoring, reporting and verifying emissions in the climate economy. *Nature Climate Change*, 5(4), 319-328. https://doi.org/10.1038/nclimate2544 | MRV requirements and costs across 15 major carbon pricing and management mechanisms. 15 authors; the RePEc citation line truncates the list, so use the full list. | Full text checked 2026-12-01 (author manuscript): supports MRV as "the cornerstone"; baselines only partly. Add issue 5(4) (see REFERENCE_CHECK.md, MRV section) |
| Batjes, N. H., Ceschia, E., Heuvelink, G. B. M., Demenois, J., le Maire, G., Cardinael, R., Arias-Navarro, C., & van Egmond, F. (2024). Towards a modular, multi-ecosystem monitoring, reporting and verification (MRV) framework for soil organic carbon stock change assessment. *Carbon Management*, 15(1), 2410812. https://doi.org/10.1080/17583004.2024.2410812 | Soil-carbon MRV; the monitoring component is the main challenge. Batjes is first author (le Maire is fifth; one search summary had this wrong). Article number, not pages. | Full text checked 2026-12-01 (version of record): soil-carbon-specific MRV, third-party verification and baselines (see REFERENCE_CHECK.md, MRV section) |
| Raina, N., Zavalloni, M., & Viaggi, D. (2024). Incentive mechanisms of carbon farming contracts: A systematic mapping study. *Journal of Environmental Management*, 352, 120126. https://doi.org/10.1016/j.jenvman.2024.120126 (open access: https://cris.unibo.it/handle/11585/963616) | Result-based and hybrid payment designs for carbon farming. | Full text checked 2026-12-01 (publisher PDF): supports result-based payments and MRV rigour; weak on baselines (see REFERENCE_CHECK.md, MRV section) |
| Michaelowa, A., Hermwille, L., Obergassel, W., & Butzengeiger, S. (2019). Additionality revisited: guarding the integrity of market mechanisms under the Paris Agreement. *Climate Policy*, 19(10), 1211-1224. https://doi.org/10.1080/14693062.2019.1628695 | Additionality testing for Article 6 market mechanisms. | Full text checked 2026-12-01 (publisher version): supports the additionality definition (see REFERENCE_CHECK.md, MRV section) |
| Richards, K. R., & Huebner, G. E. (2012). Evaluating protocols and standards for forest carbon-offset programs, Part A: additionality, baselines and permanence. *Carbon Management*, 3(4), 393-410. https://doi.org/10.4155/cmt.12.38 | Forest offset protocols: additionality, baselines, permanence. | Full text checked 2026-12-01 (publisher free-access HTML): supports the additionality definition (see REFERENCE_CHECK.md, MRV section) |
| Richards, K. R., & Huebner, G. E. (2012). Evaluating protocols and standards for forest carbon-offset programs, Part B: leakage assessment, wood products, validation and verification. *Carbon Management*, 3(4), 411-425. https://doi.org/10.4155/cmt.12.39 | Part B: leakage, wood products, validation and verification. "Richards & Huebner 2012" is two papers; cite the part(s) used (2012a, 2012b). | Citation verified; content not read |
| Biodiversity Credit Alliance (BCA), International Advisory Panel on Biodiversity Credits (IAPB), & World Economic Forum (WEF). (2024, October). *High-level principles to guide the biodiversity credit market* (Working paper; working draft of the joint BCA, IAPB and WEF working group). World Economic Forum. https://www3.weforum.org/docs/WEF_High_level_Principles_to_Guide_the_Biodiversity_Market_2024.pdf | 21 high-level principles, including additionality (5), baselines (6), durability (7), leakage (8), monitoring, reporting and verification (9) and third-party audits (10). Copyright 2024 BCA, IAPB and WEF, CC BY-NC-SA 4.0. Note it is a working draft, not a final standard. | Superseded: the October 2024 file is a working draft with placeholders. Cite the final: World Economic Forum. (2025). *High-level principles to guide the biodiversity credit market* [White paper], published 15 July 2025, https://www3.weforum.org/docs/WEF_High_Level_Principles_to_Guide_the_Biodiversity_Credit_Market_2025.pdf (joint WEF/BCA/IAPB working group; © WEF). Full text of both read 2026-12-01; HLP 1, 5, 6, 9, 10 unchanged (see REFERENCE_CHECK.md, MRV section) |
| Probst, B. S., Toetzke, M., Kontoleon, A., Díaz Anadón, L., Minx, J. C., Haya, B. K., Schneider, L., Trotter, P. A., West, T. A. P., Gill-Wiehl, A., & Hoffmann, V. H. (2024). Systematic assessment of the achieved emission reductions of carbon crediting projects. *Nature Communications*, 15, 9562. https://doi.org/10.1038/s41467-024-53645-z (open access: https://pmc.ncbi.nlm.nih.gov/articles/PMC11564741) | Optional. "We estimate that less than 16% of the carbon credits issued to the investigated projects constitute real emission reductions" (abstract; 11% cookstoves, 16% SF6, 25% avoided deforestation, 68% HFC-23; no significant reductions for wind and improved forest management). | Full text checked 2026-12-01 (publisher HTML) (see REFERENCE_CHECK.md, MRV section) |
| Romm, J., Lezak, S., & Alshamsi, A. (2025). Are carbon offsets fixable? *Annual Review of Environment and Resources*, 50, 649-680. https://doi.org/10.1146/annurev-environ-112823-064813 | Optional. Systematic review concluding that most offset types have persistent quality problems; the authors call for phasing out most non-removal credits. Content from the Oxford Smith School release (https://www.smithschool.ox.ac.uk/news/carbon-offsets-have-failed-25-years-and-most-should-be-phased-out-research-0); the article page blocked automated access. | Full text checked 2026-12-01 (publisher HTML): the phase-out recommendation is for non-CDR (non-CO2-removal) offsets (see REFERENCE_CHECK.md, MRV section) |

## 6. Data sources (real-landscape robustness check)

Used to build the real-landscape banks (`prepare_landscapes.py`; details, access dates and resolutions in
`results/real_landscapes/PROVENANCE.md`). Citation formats checked against each provider's own guidance on
2026-11-30 unless marked otherwise. Not used: USGS PAD-US, UNEP-WCMC WDPA, OpenET, land use change records,
Fields of The World (parcels are 800 m grid cells).

- **USDA NASS Cropland Data Layer, 2025** (30 m; county clips via CropScape `GetCDLFile`). Citation as given in
  the CDL metadata ("How might this data set be cited?", NASS CDL metadata page): United States Department of
  Agriculture (USDA) National Agricultural Statistics Service (NASS), 2026-02-27, Cropland Data Layer: USDA NASS,
  USDA NASS Marketing and Information Services Office, Washington, D.C. https://croplandcros.scinet.usda.gov/
  (2025 CDL; accessed 2026-11-29). **Status: format checked.**
- **gNATSGO rasters (`mukey`, `nccpi3all`), FY2020 release** (item datetime 2020-07-01; gSSURGO-based in Nebraska
  and Colorado), via Microsoft Planetary Computer (`gnatsgo-rasters`, CC0-1.0). NRCS format: Soil Survey Staff.
  Gridded National Soil Survey Geographic (gNATSGO) Database for the Conterminous United States. United States
  Department of Agriculture, Natural Resources Conservation Service. Available online at
  https://nrcs.app.box.com/v/soils (FY2020 official release). Accessed via
  https://planetarycomputer.microsoft.com/dataset/gnatsgo-rasters. **Status (2026-11-30): format checked against the NRCS page (Wayback copies, Dec 2020 to Feb 2022), which gives
  the release as "December 1, 2020 (FY2020 official release)" and the source as https://nrcs.app.box.com/v/soils.
  Caveat: Planetary Computer's item date is 2020-07-01, so its copy cannot be confirmed as that release.**
- **National Commodity Crop Productivity Index (NCCPI), version 3** (`nccpi3all`, all crops). NRCS, User Guide for
  the National Commodity Crop Productivity Index (NCCPI) Version 3.0 (2022),
  https://www.nrcs.usda.gov/sites/default/files/2023-08/NCCPI-User-Guide.pdf. **Status (2026-11-30): corrected from the PDF (Wayback copy):
  Albers, M. A., Dobos, R. R., & Robotham, M. P. (2022). User guide for the National Commodity Crop Productivity
  Index (NCCPI), version 3.0. USDA NRCS, Soil and Plant Science Division.**
- **SSURGO component and horizon tables via Soil Data Access** (`om_r`, `comppct_r`, horizon depths). Soil Survey
  Staff, Natural Resources Conservation Service, United States Department of Agriculture. Soil Survey Geographic
  (SSURGO) Database. Available online at https://sdmdataaccess.sc.egov.usda.gov. Accessed 2026-11-29. **Status (2026-11-30):
  verified against the Soil Data Access citation page (NRCS writes the access date as 11/29/2026).**
- **Rangeland Analysis Platform, vegetation cover v3** (2016-2025; bands 1 annual forb/grass, 2 bare ground,
  4 perennial forb/grass, 5 shrub, 6 tree). Attribution as requested in the v3 README: Allred, B.W., B.T.
  Bestelmeyer, C.S. Boyd, C. Brown, K.W. Davies, M.C. Duniway, L.M. Ellsworth, T.A. Erickson, S.D. Fuhlendorf,
  T.V. Griffiths, V. Jansen, M.O. Jones, J. Karl, A. Knight, J.D. Maestas, J.J. Maynard, S.E. McCord, D.E. Naugle,
  H.D. Starns, D. Twidwell, and D.R. Uden. 2021. Improving Landsat predictions of rangeland fractional cover with
  multitask learning and uncertainty. Methods in Ecology and Evolution. https://doi.org/10.1111/2041-210x.13564.
  Data CC0. **Status: format checked (README).**
- **Rangeland Analysis Platform, net primary production v3** (2015-2024; band 2 perennial forb/grass).
  Attribution as requested in the NPP v3 README: Robinson, N.P., M.O. Jones, A. Moreno, T.A. Erickson, D.E.
  Naugle, and B.W. Allred. 2019. Rangeland productivity partitioned to sub-pixel plant functional types. Remote
  Sensing 11:1427. https://doi.org/10.3390/rs11121427; and Allred et al. 2021 (above). **Status: format checked
  (README).**
- **NASA POWER, daily `PRECTOTCORR`** (corrected precipitation, MERRA-2 source, community AG, 1984-2023; one point
  per region). POWER's referencing guide asks for both references: "The data was obtained from National Aeronautics
  and Space Administration (NASA) Langley Research Center's Prediction Of Worldwide Energy Resources (POWER) project
  funded through the NASA Earth Science Division." and "The data was obtained from the POWER Project's Daily API
  v2.10.5 on 2026/11/29." (version from the API response header). https://power.larc.nasa.gov. The POWER project
  also asks to be told of publications (larc-power-project@mail.nasa.gov). **Status: format checked.**
- **U.S. Drought Monitor, Drought Severity and Coverage Index** (county, weekly, 2000-2023; used only to check the
  weather series). Suggested citation (DSCI page): Akyuz, F. A. 2017. Drought Severity and Coverage Index. United
  States Drought Monitor. https://droughtmonitor.unl.edu/About/AbouttheData/DSCI.aspx. Credit line: "The U.S.
  Drought Monitor is produced through a partnership between the National Drought Mitigation Center at the
  University of Nebraska-Lincoln, the United States Department of Agriculture, the National Oceanic and
  Atmospheric Administration and the National Aeronautics and Space Administration." Accessed 2026-11-29.
  **Status: format checked.**

### Cheatgrass rasters (real-landscape robustness check; served by the author's Invasive Species API)

The API is an author-developed service (thanks to MillPont Inc.); cite the rasters, not the
API. The API README links two ScienceBase items; both were opened on 2026-11-30.

- **Cheatgrass percent cover (the cover layer; used only as a cross-check, see PROVENANCE.md).** **Status:
  confirmed by Austin (2026-11-30).** USGS ScienceBase item USGS:66a167dad34ec831f2c2c352, "Fractional Estimates
  of Multiple Exotic Annual Grass (EAG) Species in the Sagebrush Biome, USA - 2023" (metadata updated July 2024),
  part of: Dahal, D., Boyte, S.P., Postma, K., Pastick, N.J., and Megard, L., 2021, Fractional Estimates of
  Multiple Exotic Annual Grass (EAG) Species in the Sagebrush Biome, USA, 2016-2023 (ver. 4.0, July 2024): U.S.
  Geological Survey data release, https://doi.org/10.5066/P9GC5JVG. File `Cheatgrass_2023Hist_PercentCover.tif`
  (2023; 0-100 %, 255 = masked: not NLCD grassland/herbaceous, or above 2,350 m). Methods paper: Dahal, D.,
  Pastick, N.J., Boyte, S.P., Parajuli, S., Oimoen, M.J., and Megard, L.J., 2022, Remote Sensing 14(4):807,
  https://doi.org/10.3390/rs14040807.
- **Second README link: ScienceBase item 66a14c62d34ec831f2c2b1cc. Identified (2026-11-30): "Bromus tectorum
  (Cheatgrass)", the cheatgrass child item of INHABIT ver. 4.0** (parent 663926f0d34e2537768ce951): Jarnevich,
  C.S., Engelstad, P., Williams, D.A., Shadwell, K.S., Reimer, C.J., Henderson, G.C., Prevéy, J.S., and Pearse,
  I.S., 2023, INHABIT species potential distribution across the contiguous United States (ver. 4.0, June 2024):
  U.S. Geological Survey data release, https://doi.org/10.5066/P14HNEJF (citation as given on the parent item;
  the child item was created 2024-07-24). Files: `occurrence-`, `abundance-` and `high-abundance-weighted-ensemble`
  (each also `-masked`), `integrated-binary-*`, model diagnostics. Companion paper: Jarnevich, C.S., et al., 2024,
  NeoBiota 96:261-278, https://doi.org/10.3897/neobiota.96.134842.
  **Is it the suitability source? Yes: confirmed by Austin (2026-11-30).** Exact layer within the item not named
  (see below). The API's configured suitability file is
  `medium-cbi-weighted-ensemble-masked.tif`. That name matches no file in ver. 3.0 or ver. 4.0, but it matches the
  ver. 4.0 method: ver. 4.0 introduced ensembles weighted by the Continuous Boyce Index (CBI), giving continuous
  0-100 relative suitability for occurrence, abundance and high abundance, while ver. 3.0 ensembles measured model
  agreement (ver. 4.0 version history and project metadata). The served values are continuous (about 17-80 in our
  parcels) on a CONUS grid with nodata 255. "Medium" probably denotes the abundance tier (between occurrence and
  high abundance), but that is a guess. An earlier note here recorded ver. 3.0 from "2023 version"; ver. 4.0's
  citation year is also 2023, and the method evidence favors ver. 4.0. **Unused in the paper** (the cheatgrass
  decision rule kept RAP as the invasive measure), so this need not be resolved unless the layer is cited.
