## 10. Results

Overview of the winners (`reports/results/step4b_final.json`, `docs/STEP4B_RESULTS.md`):

| Question | Winner | Score | Baseline | Data |
|---|---|---|---|---|
| Q1a hard day tomorrow | TabPFN v3, trained on real data | Mean gain +0.027 AUROC over "like today"; CI above 0 on 4 of 6 datasets; nested +0.025 | "Like today" 0.58-0.78 | Real, 6 datasets |
| Q1b any hard day in the next 3 days | Stack (TabPFN v3, TabICL v2, AutoGluon, LightGBM) | Mean gain +0.020; CI above 0 on 1 of 6; nested +0.013 | 0.55-0.73 | Real |
| Q2 illness check | GRU over the last 28 days | Bench AUROC 0.803 (randomised 0.750) | Resting HR above usual 0.588 | SYNTHETIC v1.7 |
| Q3 cycle pattern | Logistic on her cycle profile | Finds 43% of built-in patterns, 1.9% false finds (randomised 54% / 1.9%) | App's test alone 25% / 2.8% | SYNTHETIC v1.7 |
| Q4 PMDD hint | Stack (TabPFN v3, TabICL v2, LightGBM, logistic) | Validation 0.914, bench 0.909 (randomised data picks TabICL v2, bench 0.925) | Week-before rule | SYNTHETIC v1.7 |
| Q12 ADHD self-check | Logistic on ASRS + WURS | AUROC 0.819 (0.707-0.904), 76 adults | Age + sex 0.375 | Real (HYPERAKTIV) |

### 10.1 Q1: hard days (real data)

![Q1 real](../../reports/figures/report/fig_q1_real.png)
*Figure 10.1. Gain over "like today" for each held-out real dataset, 95% CI (`scripts/report_figures.py`). Blue = CI above 0.*

| Held-out dataset | People | "Like today" (Q1a) | TabPFN v3 (Q1a) | Gain [95% CI] | Per-person AUROC | "Like today" (Q1b) | Stack (Q1b) |
|---|---|---|---|---|---|---|---|
| PMData | 16 | 0.612 | 0.633 | +0.021 [-0.007, 0.044] | 0.616 | 0.566 | 0.589 |
| LifeSnaps | 43 | 0.581 | 0.611 | +0.030 [0.012, 0.048] | 0.585 | 0.548 | 0.591 |
| IFH Affect | 21 | 0.601 | 0.626 | +0.025 [0.003, 0.046] | 0.611 | 0.591 | 0.600 |
| OpenMHC | 435 | 0.698 | 0.729 | +0.032 [0.018, 0.045] | 0.558 | 0.677 | 0.677 |
| fem-state | 43 | 0.784 | 0.806 | +0.022 [0.006, 0.038] | 0.758 | 0.725 | 0.742 |
| RELAX | 29 | 0.660 | 0.692 | +0.032 [-0.023, 0.091] | 0.638 | 0.589 | 0.615 |

Sources: `step4b_real_<dataset>.json` (rule), `step4b_gpu_real_<dataset>.json` (models). At the warning threshold TabPFN v3 gives about 6 warnings a month; 37-63% of warnings are right and 31-48% of hard days are warned, depending on the dataset.

What else was learned:
- Her own recent check-ins carry the forecast; watch-only models are near chance (synthetic 0.52-0.54; real data: median gain -0.12 in the step-4a search).
- Step 4a (OpenMHC, confirmed on 217-218 new people): hard day tomorrow 0.714 vs rule 0.672 (+0.041, CI +0.022 to +0.060); next 3 days +0.040; the gain comes mostly from telling people apart (per-person median 0.555).
- The real-trained logistic is close to the winners (Q1b +0.018, CI above 0 on 3 of 6); the GRU on real data gains only +0.011 / +0.010 (amendment 4).
- On SYNTHETIC v1.7, GRU-based models win Q1 (GRU + LightGBM bench 0.652 / 0.638), an advantage that does not carry over to the small real datasets.
- Groups (synthetic): women 0.64, men 0.62; natural cycle 0.65, hormonal 0.63, no cycle 0.62.

### 10.2 Q2: illness check (SYNTHETIC)

The GRU over the last 28 days reaches bench AUROC 0.803 vs 0.588 for "resting HR above her usual" (gain +0.18 to +0.26). Respiratory rate is the strongest illness signal, then wrist temperature, sleep efficiency and resting HR (step 4b SHAP, v1.6). There are no real illness labels, so the app shows only "body signals above your usual", marked experimental.

### 10.3 Q3 cycle pattern and Q4 PMDD hint (SYNTHETIC + real checks)

- Q3: the logistic model finds 43% of built-in cycle patterns with 1.9% false finds; the app's statistical test alone finds 25% with 2.8%. Real check: in fem-state, a "hardest window" taken from 2-3 cycles did not repeat in the left-out cycle (37% vs 51% for a random window), which supports showing a pattern only when the test finds one. Power of the app's test (simulation): 90 days, effect 1.0 SD in period days 1-3: 50%; 180 days: 75%.
- Q4: stack bench AUROC 0.909 (base rate 0.22); the premenstrual rule agrees with a simplified C-PASS criterion in 95% of 37 cycles; the C-PASS port matches the R reference for 20 of 20 women. Q4 is shown in the doctor report only.

### 10.4 Checks with known truth: Q5, Q6, trends (SYNTHETIC v1.7)

![Checks](../../reports/figures/report/fig_checks.png)
*Figure 10.2. Found vs false alarm for the three checks (`scripts/report_figures.py`, data `step4c_checks_v1_7_fixed.json`).*

| Check | Result | Meaning for the app |
|---|---|---|
| Q6 "What came with my harder days?" | Built-in links flagged in 8.2% of tests, non-existent links in 6.7% (with correction 2.2% vs 1.0%) | Per person, real and chance links cannot be told apart within 6 months: show "possible, not proven" or across many people |
| Q5 medication x cycle (58 medicated women with a natural cycle) | Found in 3.1% of affected women, false alarms 3.8% | Not detectable from her own data: doctor-report topic only |
| Trends | Restless +1 point: found in 39% within 2 weeks (false 0.9%); overload: 43% (false 2.6%); sleep -30 min: 5.6% (false 1.9%) | Trend cards work for clear check-in changes, not for small sleep changes |

### 10.5 Q12 ADHD self-check and Q13 period symptoms

- Q12 (real, HYPERAKTIV): ASRS + WURS AUROC 0.819 [0.707, 0.904] in 76 adults (0.838 [0.752, 0.910] in the 94 with both totals, the app model); attention test 0.756; watch only 0.367; adding the watch lowered the score (0.773). Caveats: the questionnaires may have informed the diagnosis; controls are clinic patients; the probability is re-scaled to the user's chosen setting.
- Q13 (exploratory, real fem-state, step 4a): sore breasts in 2 days 0.90 vs 0.84 for the rule, cramps in the next 3 days 0.84 vs 0.80, fatigue tomorrow 0.82 vs 0.76: close but not significant after correction, so these are pilot hypotheses. Body symptoms are far more predictable than emotional ratings.

### 10.6 Synthetic -> real transfer

Models trained only on synthetic data lose to "like today" on real data: LightGBM mean gain v1.7 -0.021, v1.6 -0.025, v1.5 -0.010. Domain randomisation did not help (v1.6 randomised -0.023 vs fixed -0.025). Combined with the real-trained logistic, v1.7 is slightly better than v1.6 (+0.014 vs +0.010 for tomorrow). One nuance: the synthetic-trained LightGBM ranks one person's days well (higher per-person AUROC than the real-trained logistic on 4 of 6 datasets, e.g. fem-state 0.78 vs 0.74) but its probabilities do not line up across people. Synthetic data are therefore used to test questions where the truth is known, not to train the app's forecast.

### 10.7 Which inputs drive each winner (importance)

![Importance](../../reports/figures/step4d_importance.png)
*Figure 10.3. AUROC lost when one input group is shuffled (`scripts/step4d_importance.py`, `reports/results/step4d_importance.json`; real data: held-out datasets, dots = 6 datasets; synthetic: validation people, dots = repeats). Q3 panel: logistic weights per 1 SD.*

| Question (model) | Most important input group (AUROC lost) | Everything else |
|---|---|---|
| Q1a tomorrow (TabPFN v3, real, 6 datasets) | Check-in answers, today and past days: 0.178 | Each other group <= 0.002 (heart, sleep, steps, temperature, cycle, weekday) |
| Q1b next 3 days (stack, real) | Check-in answers: 0.134 | Each other group <= 0.001 |
| Q2 illness (GRU, SYNTHETIC v1.7, AUROC 0.772 on 10,000 validation windows) | Heart and breathing 0.088, wrist temperature 0.059, movement 0.040, sleep 0.031 | Check-in answers 0.012; the rest about 0 |
| Q4 PMDD hint (stack, SYNTHETIC, validation AUROC 0.912) | App's pattern test 0.132, cycle profile 0.113 | ADHD / questionnaires 0.017; single strongest input: pattern-test difference 0.070, then "harder on days 4-8" 0.041 |
| Q3 cycle pattern (logistic, SYNTHETIC) | Largest weight: ADHD (2.97 per SD) | Pattern-test difference 0.69, harder in period days 1-3 0.63 |

Reading: the real forecast relies almost entirely on her own check-ins; the watch signals add nothing measurable to it, as in the November ablation (section 5). The watch matters where the body changes: the illness check uses heart, breathing and temperature. The Q3 weight on ADHD is a property of the synthetic data (cyclical responders were generated only among women with ADHD, 54% vs 0%), not a finding. TabICL v2 is not fully reproducible between runs (max difference 0.10-0.12, Spearman 0.98-0.99); TabPFN v3, AutoGluon, LightGBM and the GRU are (max difference < 0.001).
