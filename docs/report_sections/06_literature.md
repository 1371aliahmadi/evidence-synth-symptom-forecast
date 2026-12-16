## 6. Literature basis

Search rules (Ali): free or sign-up-only sources, Consensus / PubMed / OpenAlex / SciSpace to find papers, the paper itself to take numbers, "(not read in full)" where only the abstract was read, verbatim quotes collected in `docs/evidence/` (Appendix C). Full tables: `docs/STEP1_RESEARCH.md` (8 Dec), archive report Part B 3 and A4.

### 6.1 ADHD, the cycle and daily life

| Topic | Finding (number) | Population | Strength | Source |
|---|---|---|---|---|
| Day-to-day variation | About 85% (inattention) and 90% (hyperactivity) of daily symptom variance is within the person | 32 young women, not diagnosed | Weak-moderate | Roberts, Eisenlohr-Moul, Martel 2018, Psychoneuroendocrinology 88:105-114 |
| Cycle, hormones | Low estradiol with higher progesterone predicts next-day symptoms; two peaks (early follicular, early luteal); strongest with high impulsivity | Same | Weak-moderate | Roberts 2018 |
| Cyclical change in ADHD | 54% (95% CI 44-64%) of 87 adults with ADHD show robust cyclical change; peaks menstrual 43%, luteal 35%, peri-ovulatory 22% | 106 naturally cycling adults with ADHD | Preprint (not peer-reviewed) | Eisenlohr-Moul et al. 2026, medRxiv |
| ADHD and PMDD | Provisional PMDD 31% (self-reported ADHD), 41% (ASRS-ADHD), 10% (no ADHD) | 715 UK women 18-34 | Moderate (recall-based) | Broughton et al. 2025, Br J Psychiatry 226:410-417 |
| Premenstrual dose increase | 30-50% higher dose around the period; all 9 improved; no control group | 9 women | Weak (case series) | de Jong et al. 2023, Front Psychiatry |
| Hormones, review | Limited evidence; menstrual irregularity OR 3.40 for persistent ADHD | 11 studies | Moderate review of weak studies | Osianlis et al. 2025 |
| Sex differences | Small; women lower than men on inattention (SMD -0.17) | 52 studies | Strong | Young et al. 2024, Psychol Med |
| Sleep regularity | Night-to-night SD of sleep duration 1.55 vs 1.16 h; mean sleep similar | 20 ADHD vs 20, Fitbit, 10 weeks | Moderate | Denyer et al. 2025, BMC Psychiatry 25:294 |
| Body clock | Delayed sleep phase in 73-78% | Adults and children | Strong | Bijlenga 2019; Coogan and McGowan 2017; Van Veen 2010 |
| Sensory sensitivity | Hypersensitivity OR 9.0 (2.92-27.71); sensory sensitivity SMD 1.17 (0.75-1.59) | 30 studies | Moderate (meta-analysis) | Jurek et al. 2025, JAACAP |
| App response time | Mean delay to notifications 19.1 vs 11.7 h; spread 15.9 vs 9.0 h | 20 ADHD vs 20 | Weak-moderate | Sankesara et al. 2025, JMIR Form Res |
| Activity and impulsivity | More activity -> more impulsivity in the next interval | 36 ADHD, 137 controls | Weak | Ruf et al. 2023 |
| HRV | Task HRV slightly lower (g = 0.20); resting HRV no difference | Mostly children | Moderate | Robe 2019; Koenig 2016 |
| Not citable | Zaritsky et al. (cycle x stimulants) and Sørensen et al. 2026 (insomnia x emotions): original papers not found, only news reports | - | - | Kept out of the numbers |

### 6.2 Wearables, cycle detection and personal models

| Source | What it says | What we took |
|---|---|---|
| Kilungeja et al. 2025, npj Women's Health (18 women, 65 cycles) | 3 phases 87% accuracy (AUC 0.96); 4 phases daily 68% (AUC 0.77) | Phase detection needs personal history |
| Specht et al. 2026, medRxiv preprint (mcPHASES, 41 women) | Calendar only 63.0%; symptoms + HSMM 67.6% for 4 phases | Period log is a strong, simple phase estimate |
| Balliu et al. 2024, npj Digit Med 7:49 | Personalised models predicted the smoothed depression trend; gain from each person's own baseline | Test 3-7 day targets; personal baselines |
| Wang and Li 2026, arXiv (FemWear) | No endpoint with a strictly positive corrected CI in the per-participant audit | Foundation models are not a shortcut |
| Tobin et al. 2017, IROS (domain randomisation) | "With enough variability in the simulator, the real world may appear to the model as just another variation" (abstract) | Domain randomisation in v1.6 (did not help transfer; section 10.6) |
| Klasnja et al. 2015; Nahum-Shani et al. 2018 | Micro-randomised trials; just-in-time adaptive interventions | Randomised support suggestions (50% none) |
| Eisenlohr-Moul et al. 2017, Am J Psychiatry (C-PASS) | Standard for diagnosing PMDD from daily ratings | C-PASS port in the doctor report |

### 6.3 Support actions

All support papers (breathing, mindfulness, music, exercise, light, noise, heat, PMS exercise, sleep programme, CBT app, focus sprints) are in section 11, each with its effect size, population and DOI, and with verbatim quotes in Appendix C.

### 6.4 Gap that shaped the project

No open dataset combines ADHD + cycle + Apple Watch + daily ratings (step 1b). The closest data (mcPHASES, the Kühner/Nayman diary study of 125 women with ADHD, the MAAM study) are credentialed or not public, so the project used real public data for everything they can answer and synthetic data, built from the numbers above, for the rest.
