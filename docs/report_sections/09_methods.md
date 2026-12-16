## 9. Methods

Plans were fixed before results (`docs/STEP4A_PLAN.md`, `docs/STEP4B_PLAN.md`, amendments 1-4); every run is in `docs/EXPERIMENT_LOG.md`; every decision in `docs/DECISIONS.md`.

### 9.1 Splits and choice rules

| Item | Rule |
|---|---|
| Synthetic splits | Women W0001-1400 train, W1401-1700 validation, W1701-2000 bench; men M0001-0700 / M0701-0850 / M0851-1000 |
| Choosing a model (synthetic) | Hyper-parameters by 5-fold cross-validation grouped by person on train; winner = best validation AUROC; bench scored once |
| Real data (Q1) | Leave one dataset out across 6 datasets (train on 5, test on the held-out one) |
| Winner (real) | Best mean gain in AUROC over "like today" across the 6 held-out datasets |
| Honest estimate (real) | Nested leave-one-dataset-out: choose the model on 5 datasets, score it on the 6th, rotate |
| Phone limit | None (Ali, 9 Dec): the best score wins |
| Step 4a search (real) | 1,368 tests on 8 datasets in half A of the people; winners confirmed once on half B; leak test with shuffled labels |

### 9.2 Metrics

AUROC (main); PR-AUC; per-person AUROC (median over people); Brier score and calibration slope; app metric at the warning threshold (her riskiest 20% of days: about 6 warnings a month): precision, recall, F1; 95% CIs by person bootstrap (1,000 draws; 500 on real data). Baselines: "like today" (tomorrow will be as hard as today, using today's score or her past hard-day rate), her own weekday + cycle-window average, resting HR above her usual (Q2), week-before rule (Q4).

### 9.3 Models compared

| Family | Models | Settings |
|---|---|---|
| Simple | Rule ("like today"), logistic regression | Median imputation + missing flags, standardised, C tuned |
| Trees | LightGBM | Tuned leaves / minimum child samples (synthetic); 400 rounds, learning rate 0.03, 15 leaves (real) |
| Neural | MLP; GRU 2 x 64 over the last 28 days of daily signals | GRU: 3 seeds, early stopping on 10% of training people, at most 150,000 training windows |
| Foundation / in-context | TabPFN v3 (research licence), TabICL v2, (phase 25: Kumo, TabPFN v2) | Context 10,000 rows (TabPFN), 10,000-20,000 (TabICL), whole people; predictions in packets of 4,096 rows, checked against 512-row packets (< 0.001) |
| AutoML | AutoGluon best_quality | 300 s (120 s for Q4), bagging folds grouped by person; fastai sub-model not installed (as in phase 25) |
| Hybrids | Stack (mean rank of TabPFN v3, TabICL v2, AutoGluon, LightGBM); GRU + LightGBM; rule + LightGBM (starts from the rule, learns a correction); ICL + ROCKET (16 MiniRocket components -> TabICL v2); real + synthetic (mean rank of real-trained logistic and synthetic-trained LightGBM) | Fixed before any GPU run (amendment 3) |

Inputs: synthetic "full_v16" feature set (check-in history, watch z-scores, cycle features, new v1.6 signals); real data: the shared transfer feature set (27 features: check-in history, check-in habit, watch worn, heart, sleep, steps, wrist temperature, weekday) plus cycle features (8). Ablations: watch only, check-in only, without new signals.

### 9.4 Checks with known truth and importance

- **Step 4c** (`scripts/step4c_checks.py`, synthetic v1.7, 450 bench people): Q6 links (built-in vs non-existent links, per person, with and without Benjamini-Hochberg correction); Q5 medication x cycle (difference-in-differences with a permutation test, true cycle windows); trends (spike-in: +1 point on restless / overload answers, -30 min sleep from day 91 in a random half).
- **Step 4d** (`scripts/step4d_importance.py`): permutation importance by input group (AUROC lost when a group is shuffled), never on bench people: held-out datasets (real), validation people (synthetic); Q3 = logistic weights.
- **Reproducibility:** every refit compared with the earlier run (LightGBM / logistic differences 0.0; TabPFN packet check < 0.001; GRU refit in step 4d max difference 3e-8).
