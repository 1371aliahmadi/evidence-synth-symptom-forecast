# Step 4b: model comparison (plan fixed 9 Dec 2026, before results; Ali: "go ahead, we revisit if needed")

Each question gets its own comparison and winner; one shared setup and one summary table. Changes later are allowed and logged (rules: `docs/DECISIONS.md`, 9 Dec).

## Shared setup

| Item | Rule |
|---|---|
| Synthetic data | Frozen v1.6 (`data/synthetic/v1_6_fixed`, `v1_6_random`) |
| Synthetic splits | Women W0001–1400 train, W1401–1700 validation, W1701–2000 bench; men M0001–0700 / M0701–0850 / M0851–1000 |
| Choice | Hyper-parameters by 5-fold cross-validation grouped by person on train; model chosen on validation; bench scored once |
| Real data (Q1) | Leave one dataset out (train on the others, test on the held-out one) |
| Main metric | AUROC |
| Secondary | PR-AUC, per-person AUROC (median), Brier + calibration (slope, intercept) |
| App metric | At the warning threshold (her riskiest 20% of days): precision, recall, F1, warnings per month |
| Optional | Decision curve (net benefit) |
| Explanation | SHAP for each winner (trees: TreeSHAP; logistic: coefficients) |
| Groups | Results also by sex and cycle status (natural / hormonal / none) |
| CIs | Person bootstrap, 1,000 draws |

## Per question

| Question | Target | Data | Inputs (ablations) | Models | Baselines |
|---|---|---|---|---|---|
| **Q1a** hard day tomorrow | Her own hard-day rule (same 5 questions; mood only in the single format) tomorrow | Real (main, 6+ datasets) + synthetic | All; without the new v1.6 signals; watch only; check-in only | Rule, logistic, LightGBM, MLP, TabICLv2, TabPFN v2 (real + synthetic); GRU (synthetic) | "Like today"; her own weekday + cycle-window average |
| **Q1b** any hard day in the next 3 days | Same rule, any of days +1..+3 (at least 2 rated) | Same | Same | Same | Same |
| **Q2** illness check | Hidden illness flag, same day | Synthetic only (no real labels) | Watch only (incl. respiratory rate); + check-in | Logistic, LightGBM, MLP | Resting heart rate above her usual (z) |
| **Q3** cycle pattern | Pattern found in women with a built-in pattern vs false alarms in women without one (no PMDD) | Synthetic natural cycles; fem-state repeat test (pattern in the first cycles repeats in the later ones) | Her ratings by cycle window | The app's statistical test (bw/cycle_pattern.py), current settings | — |
| **Q4** PMDD hint | PMDD flag (synthetic); C-PASS method on real DRSP data | Synthetic natural cycles + C-PASS (20 people) | Per-person cycle profile | Logistic, LightGBM, TabICLv2 | Week-before minus week-after rule (C-PASS style) |
| **Q1 transfer** | Q1a on real data | Trained on synthetic v1.6 fixed vs randomised (vs v1.5) | Transfer feature set | Logistic, LightGBM | Real-trained model; real-vs-synthetic classifier |

## Checks (synthetic, where the truth is known)

| Check | Question | Pass if |
|---|---|---|
| "What came with harder days" | Q6 | Finds the built-in links (short sleep, illness, stress periods, cramps) more often than false links |
| Medication × cycle | Q5 | Shows the pattern for people whose dose matters by window; none where it does not (note: v1.6 has no medication × cycle effect built in, so this checks for false patterns) |
| Symptom trends | Areas 2, 4, 8 | When restless, sensory overload or sleep really shifts, the trend card notices within N weeks; false-trend rate on stable people |

## Order and who runs what

1. Features for v1.6 (fixed + randomised) incl. the new signals (long run).
2. Synthetic Q1, Q2 (tabular models): Ali.
3. Synthetic Q3, Q4 (light).
4. Real Q1 (leave one dataset out) + transfer: Ali.
5. GPU models (GRU, TabPFN, TabICL): Ali.
6. Checks.
7. Summary table + SHAP.

## Amendment 3 (9 Dec 2026, evening, written before any GPU run)

**Why:** Ali decided there is no "must run on the phone" limit; each question takes the model with the best score (`docs/DECISIONS.md`). The GPU and foundation models of item 5 are therefore real candidates now, and hybrids are added. Script: `scripts/step4b_gpu.py`; shared code: `bw/model/fm_models.py` (wrappers copied from the tested phase-25 code). The CPU results of 9 Dec stay unchanged; the new models are added next to them.

**Fixed before running (no model or combination is chosen after seeing scores):**

| Where | New models | Hybrids |
|---|---|---|
| Synthetic Q1a, Q1b, Q2 (full_v16 inputs) | TabPFN v3 (10,000 context rows), TabICL v2 (10,000), AutoGluon (100,000 rows, 300 s, folds by person), GRU 2×64 over the last 28 days (3 seeds) | Stack = mean rank of TabPFN v3, TabICL v2, AutoGluon, LightGBM; GRU + LightGBM (mean rank); rule + LightGBM (LightGBM starts from the "like today" rule and learns a correction) |
| Synthetic Q4 (cycle profile) | TabPFN v3, TabICL v2, AutoGluon (120 s) | Stack = mean rank of TabPFN v3, TabICL v2, LightGBM, logistic |
| Real Q1a, Q1b (6 datasets, leave one out) | TabPFN v3 (10,000), TabICL v2 (20,000), AutoGluon (all rows, 300 s) | Stack (TabPFN v3, TabICL v2, AutoGluon, LightGBM); ICL + ROCKET (16 MiniRocket components → TabICL v2); real + synthetic (mean rank of real-trained logistic and v1.6-trained LightGBM); rule + LightGBM |

**Choice:** synthetic = best validation AUROC among all step-4b models (bench scored once). Real = best mean gain over "like today" across the 6 datasets; the number we report as honest is the **nested** estimate: choose the model on 5 datasets, score it on the 6th, rotate over all 6.

**Other rules:** warning threshold for new real-data models = 80th percentile of the model's own predictions on that dataset (about 6 warnings a month). Rank-based hybrids give ranks, not probabilities: their Brier and calibration are not interpreted. Reproducibility check built in: LightGBM / logistic refit inside the new script must give the same validation AUROC as the 9 Dec files (tested: difference 0.0). Q3 keeps its two methods (not in this amendment). Q4 for the randomised data needs `step4b_cycle_pmdd.py synth random` first.

**Code test (cloud, no real data):** synthetic people stood in for the 6 real datasets and LightGBM stood in for the GPU models (`--fake`, results only in `*_debug` files, never reported). All stages, the cache/resume, the nested choice and the reproducibility check ran without errors.

## Amendment 4 (10 Dec 2026, 04:50, after the first final results)

**What:** the GRU (2 × 64, last 28 days of the transfer signals `SEQ_T`, 3 seeds, early stopping on 10% of the training people) and the GRU + LightGBM hybrid (mean rank) are added to the real-data comparison, trained on the 5 other datasets as all real models. Script: `scripts/step4b_gpu.py real <dataset>` (`R_gru`, `H_gru_lgb`).

**Why, and honestly when:** the GRU won all day-level questions on synthetic v1.7, but amendment 3 had it on synthetic data only. Ali decided to add it after seeing the final results. Because it is added after the results, the nested leave-one-dataset-out estimate is the number we report for whichever model wins; the comparison rules are otherwise unchanged.

**Code test (cloud, stand-in data, `--fake`):** both new models ran on all stages; refits still reproduce exactly.
