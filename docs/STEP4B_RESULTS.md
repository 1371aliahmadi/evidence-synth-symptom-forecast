# Step 4b results: model comparison (9 Dec 2026)

Plan: `docs/STEP4B_PLAN.md`. Runs: `docs/EXPERIMENT_LOG.md`. Numbers: `reports/results/step4b_*.json` / `_table.csv`. Model chosen on validation people; bench people scored once. SYNTHETIC = frozen v1.6 (fixed settings unless stated).

## Winners

| Question | Data | Winner | Bench / real score | Baseline | Gain (95% CI) |
|---|---|---|---|---|---|
| **Q1a** hard day tomorrow | Real, 6 datasets (leave one out) | **Logistic trained on real data** | AUROC 0.60–0.79 by dataset | "Like today" 0.58–0.78 | Mean +0.018; CI above 0 on 3 of 6 datasets |
| Q1a | Synthetic | LightGBM, check-in inputs | AUROC 0.637, per-person 0.629 | 0.578 | +0.034 to +0.084 |
| **Q1b** any hard day in the next 3 days | Real, 6 datasets | **Logistic trained on real data** | AUROC 0.59–0.73 | 0.55–0.73 | Mean +0.018; CI above 0 on 3 of 6 |
| Q1b | Synthetic | LightGBM, all inputs | AUROC 0.625 | 0.549 | +0.050 to +0.102 |
| **Q2** illness check | Synthetic only | **LightGBM, all inputs** | AUROC 0.731, per-person 0.730 | Resting HR above usual 0.552 | +0.133 to +0.222 |
| **Q3** cycle pattern | Synthetic (193 bench women) | **Logistic on her cycle profile** | Found 43% of built-in patterns, 2.8% false finds, right window 81% | App test alone: 36% / 5.6% | — |
| **Q4** PMDD hint | Synthetic | **LightGBM on her cycle profile** | AUROC 0.866 (PR-AUC 0.64, base rate 0.22) | Week-before rule 0.803 | — |

App metric at the warning threshold (Q1a synthetic winner): 6 warnings a month, 42% of warnings right, 32% of hard days warned. Calibration slopes 0.86–1.10.

## What the comparison shows

1. **Her own recent check-ins carry the forecast.** SHAP top inputs for Q1: hard today, past hard-day rate, today's score vs her usual, overwhelm. Watch-only models: AUROC 0.52–0.54, near chance (as on real data in step 4a).
2. **The new v1.6 signals do not help Q1** (all inputs 0.635 vs without them 0.630; differences within noise) **but drive Q2**: respiratory rate is the top illness signal, followed by wrist temperature, sleep efficiency and resting heart rate.
3. **Groups:** Q1a works similarly for women (0.64) and men (0.62), natural cycle (0.65), hormonal (0.63) and no cycle (0.62).
4. **Weekday + cycle baseline** stays at chance (0.50–0.52; per person 0.45–0.47). The hard-day label is relative to her own last 4 weeks, so her long-term weekday rate carries no information (within-person lag-7 r = −0.004).
5. **Synthetic → real transfer:** models trained only on synthetic data lose to the rule on pooled AUROC (mean −0.010 to −0.051), worst on OpenMHC. **Domain randomisation did not help** (v1.6 randomised −0.023 vs fixed −0.025 vs v1.5 −0.010 for LightGBM), so by the plan's rule it is not used for transfer claims. One honest nuance: the synthetic-trained LightGBM has a **higher per-person AUROC** than the real-trained logistic on 4 of 6 datasets (e.g. PMData 0.65 vs 0.60, fem-state 0.78 vs 0.74), i.e. it ranks one person's days well but its probabilities do not line up across people.
6. **Real checks:** our premenstrual rule agrees with a simplified C-PASS criterion in 95% of 37 cycles; in fem-state a "hardest window" from 2–3 cycles does not repeat in the left-out cycle (37% vs 51% for a random window), which supports showing a pattern only when the statistical test finds one.

## Choices for the app (to confirm with Ali)

| Question | Model in the app | Why |
|---|---|---|
| Q1a, Q1b | Logistic trained on the real datasets (as now) | Beats the rule on real data, tiny, explainable, runs on the phone |
| Q2 | LightGBM (synthetic-trained) as a research prototype; shown only as "body signals above your usual" | No real illness labels to validate |
| Q3 | Logistic on the cycle profile + the app's test | Fewest false finds at the most patterns found |
| Q4 | LightGBM on the cycle profile; in the doctor report only | Best on validation; the simple rule is the explainable fallback |

## Final winners (10 Dec 2026, after amendment 3 and synthetic v1.7)

Rule (Ali, 9 Dec): the best score wins, no phone limit. Real data: best mean gain over "like today" across the 6 datasets, honest estimate = nested (chosen on 5 datasets, scored on the 6th). Synthetic: best validation AUROC, bench scored once; main = v1.7 fixed, v1.7 randomised = robustness. v1.6 results stay above as history. Numbers: `reports/results/step4b_final.json`.

| Question | Winner (used in the app) | Score | Baseline | Notes |
|---|---|---|---|---|
| Q1a hard day tomorrow | **TabPFN v3 trained on the real datasets** | mean gain +0.027 AUROC over "like today", CI above 0 on 4 of 6 datasets; **nested +0.025** (picked in 5 of 6 rotations) | "like today" 0.58-0.78 | runner-up: stack hybrid +0.026 |
| Q1b any hard day in the next 3 days | **Stack hybrid** (mean rank of TabPFN v3, TabICL v2, AutoGluon, LightGBM; real-trained) | mean gain +0.020, CI above 0 on 1 of 6; **nested +0.013** (+0.015 before amendment 4) | "like today" 0.55-0.73 | logistic is close (+0.018, CI above 0 on 3 of 6): the difference is within noise |
| Q2 illness check (synthetic only) | **GRU** over the last 28 days | v1.7 bench AUROC 0.803 (gain over resting-HR rule +0.18 to +0.26); randomised 0.750 | resting HR above usual 0.588 | no real illness labels |
| Q3 cycle pattern | **Logistic on her cycle profile** | v1.7: finds 43% of built-in patterns with 1.9% false finds (randomised: 54% / 1.9%) | the app's test alone: 25% / 2.8% | |
| Q12 ADHD self-check (real data, phase 15) | **Logistic on ASRS + WURS** | AUROC 0.819 (95% CI 0.707-0.904), 76 adults from a psychiatric clinic (HYPERAKTIV), people kept out of training | age + sex 0.375 | best of 11 input sets; adding the attention test (0.816) or wrist data (0.773) did not help; caveats: the questionnaires may have informed the diagnosis, and the controls are clinic patients |
| Q4 PMDD hint | **Stack** (TabPFN v3, TabICL v2, LightGBM, logistic) | v1.7 validation 0.914, bench 0.909 | week-before rule | randomised data picks TabICL v2 (bench 0.925) |

On synthetic v1.7 the GRU-based models win Q1 (GRU + LightGBM bench 0.652 / 0.638). **Amendment 4 (real data):** the GRU alone gains only +0.011 (tomorrow) and +0.010 (next 3 days) over "like today", the GRU + LightGBM hybrid +0.020 and +0.019; neither beats the winners, so the winners stay. The GRU's advantage on synthetic data does not carry over to the small real datasets. Adding a candidate also lowered the nested estimate for Q1b from +0.015 to +0.013, a small example of the selection effect the nested check guards against.

**Synthetic -> real transfer with v1.7:** models trained only on synthetic data still lose to "like today" on real data (LightGBM v1.7 -0.021, v1.6 -0.025, v1.5 -0.010 mean gain); combined with the real-trained logistic, the v1.7 version is slightly better than the v1.6 one (+0.014 vs +0.010 for tomorrow).

**Checks:** every refit reproduced the earlier CPU numbers exactly (difference 0.0, all 6 real datasets and all synthetic tasks); TabPFN packet check below 0.001 in every run; no model failed. AutoGluon ran without its fastai sub-model (as in phase 25).

## Checks with known truth (step 4c, synthetic v1.7, bench people; `reports/results/step4c_checks_v1_7_fixed.json`)

| Check | Result | What it means for the app |
|---|---|---|
| **Q6 "What came with my harder days?"** (per person, hard days vs other days) | Built-in links found in 8.2% of tests, links that do not exist in 6.7% (with correction across contexts: 2.2% vs 1.0%) | Per person, the app cannot tell real from chance links within 6 months: the built-in links are as weak as in real data (step 1c). Show only as "possible, not proven", or across many people |
| **Q5 medication x cycle** (58 medicated women with a natural cycle) | Found in 3.1% of affected women, false alarms in 3.8% of the others | Not detectable from 6 months of her own data, even with the true cycle windows: keep it as a doctor-report topic (8 Dec decision), no automatic message |
| **Trends** (spike-in: +1 point restless / overload, -30 min sleep from day 91) | Restless: found in 39% within 2 weeks (40% by 6 weeks), false 1-2%; sensory overload: 43% (44%), false 3-6%; sleep -30 min: 6% (10%), false 2% | Check-in trend cards work for clear changes; a 30-minute sleep change is lost in normal night-to-night variation |

