# Scripts index

Run every script from the project folder (`brain_weather`). "Current" = part of the present pipeline. "History" = earlier steps, kept so their results can be traced; their numbers are in `docs/archive/`.

## Build data (real datasets, local only)
| Script | What it does | Status |
|---|---|---|
| `build_daily.py` | Shared daily table per dataset + quality report | current |
| `build_ifh.py` | IFH Affect (Oura + daily PANAS) → daily table | current |
| `build_openmhc_hourly.py` | OpenMHC daily sleep, steps, activity, night heart rate | current |
| `build_relax.py` | RELAX (8-item evening check-in, night heart rate) → daily table | current |

## Real-data analyses (Plan A)
| Script | What it does | Status |
|---|---|---|
| `phase3_baseline.py` | Days until a personal baseline is stable | history |
| `phase4_forecast.py`, `phase4b_validated.py`, `phase4c_v13.py`, `phase4d_v14.py`, `phase4e_trend.py` | Forecast versions v1 → v1.4 (old app models) | history |
| `phase5_cycle.py`, `phase5b_pmdd_symptoms.py` | Cycle module; hard days around menstruation | history |
| `phase6_adhd.py` | ADHD and confounder checks | history |
| `phase7_stress.py` | Stress session vs workout | history |
| `phase8_simulation.py`, `phase8b_cycle_variants.py`, `phase8c_cycle_v2.py` | Cycle simulations | history |
| `phase10_what_watch_measures.py` | What the watch measures well | current (findings) |
| `phase11_conditions.py` | Other conditions in OpenMHC | current (findings) |
| `phase12_flags_validate.py`, `phase12b_figo_robust.py` | Health-flag engine checks | current (app flags) |
| `phase13_femstate.py` | Real cycle effects in fem-state | current (findings) |
| `phase14_ablation.py` | Where the forecast comes from; CIs | current (findings) |
| `phase15_screening.py`, `phase15b_screening_app_model.py` | ADHD screening (HYPERAKTIV) | current (app screening) |
| `phase16_confidence_gate.py` | "Speak only when confident" gate | current (app gate) |
| `phase17_personal_cycle_pattern.py`, `phase17b_null_simulation.py`, `phase17c_power.py` | Personal cycle-pattern test, false alarms, power | current (Q3) |
| `phase18_learning_loop.py` | Self-learning, verifier, fewer check-ins | current (findings) |

## Synthetic data (Plan B)
| Script | What it does | Status |
|---|---|---|
| `phase19_real_patterns.py`, `phase21_synth_settings_from_data.py`, `phase22_close_assumptions.py` | Generator settings from our real data (aggregates only) | current |
| `phase20_synth_checks.py` | Realism checks of a synthetic version | current |

## Models
| Script | What it does | Status |
|---|---|---|
| `phase23_models.py` | Tabular models for Q1–Q4 on synthetic data | current |
| `phase23b_seq.py` | Sequence models for Q1 (GRU, LSTM, TCN, Transformer) | current |
| `score_bench.py` | Score answers on the benchmark women | current |
| `phase24_real_transfer.py` | Synthetic vs real training, tested on 6 real datasets | current |
| `phase25_newmodels.py` | Leaderboard models (foundation models, AutoGluon …) | current |
| `export_app_model.py` | Q1 phone model (JSON) + golden tests | current |

## Hand-over and demos
| Script | What it does | Status |
|---|---|---|

## Step 1-3 (Dec 2026 plan)
| Script | What it does | Status |
|---|---|---|
| `step1c_correlation_map.py` | Within-person symptom x watch-signal correlations on 7 real datasets | current |
| `step3a_aggregates.py` | Real-data levels and spreads by sex (OpenMHC, LifeSnaps, PMData, IFH) | current |
| `step3a_hyperaktiv_asrs.py` | HYPERAKTIV ASRS total gap (restless cross-check) | current |
| `step3a_paper_arithmetic.py` | All arithmetic on published numbers used in v1.6 settings | current |
| `step3c_generate_v1_6.py` | Generate synthetic v1.6, fixed and randomised | current |
| `step3c_realism_checks.py` | Realism checks of v1.6 vs real data and paper targets | current |
| `step3d_calibrate_v1_6.py` | Calibrates restless and overload answers to the published gaps | current |
| `step3d_freeze_v1_6.py` | Freezes v1.6 (sha256 of generator, settings, data) | current |

## Reproducibility pass (9 Dec 2026): earlier ad-hoc calculations, now saved and rerun
| Script | What it does | Status |
|---|---|---|
| `repro_v1_5_calibrations.py` | Log of the hand calibrations in v1.5 settings | current |
| `repro_step1c_summary.py` | Robust filter and summary numbers of the step 1c map | current |
| `repro_source_tag_counts.py` | Source-tag counts in v1.5 and v1.6 settings | current |
| `repro_openmhc_counts.py` | People and person-days per OpenMHC HealthKit series | current |
| `repro_cpass_convert.py` | C-PASS .rda to CSV conversion check | current |

## Step 4a: question search on real data (plan: docs/STEP4A_PLAN.md)
| Script | What it does | Status |
|---|---|---|
| `step4a_load_finnish.py` | Daily table from the Finnish loneliness dataset (Oura, EMA, screen time) | current |
| `step4a_question_search.py` | Which symptoms can be forecast, how far ahead, from what; search half + confirmation half | current |
| `step4a_symptom_network.py` | How symptoms move together within a person (same day, next day), clusters | current |

## Step 4b: model comparison (plan: docs/STEP4B_PLAN.md)
| Script | What it does | Status |
|---|---|---|
| `step4b_features.py` | v1.6 daily features + labels (tomorrow, next 3 days, illness), 4 feature sets | current |
| `step4b_synth_models.py` | Q1a, Q1b, Q2 on synthetic v1.6: rule, weekday+cycle baseline, logistic, LightGBM, MLP; metrics, groups, SHAP | current |
| `step4b_cycle_pmdd.py` | Q3 cycle pattern + Q4 PMDD on synthetic v1.6; real checks (fem-state leave-one-cycle-out, C-PASS rule) | current |
| `step4b_real.py` | Q1a, Q1b on 6 real datasets (leave one dataset out) + transfer from synthetic v1.5 / v1.6 fixed / random | current |

### Step 4b, amendment 3: GPU / foundation models and hybrids (plan: docs/STEP4B_PLAN.md, amendment 3)
| Script | What it does | Output |
|---|---|---|
| `step4b_gpu.py synth fixed` / `synth random` | TabPFN v3, TabICL v2, AutoGluon, GRU + 3 hybrids for Q1a, Q1b, Q2 on synthetic v1.6; Q4 models (fixed) | `reports/results/step4b_gpu_synth_<mode>.json` |
| `step4b_gpu.py real <dataset>` | TabPFN v3, TabICL v2, AutoGluon + 4 hybrids, leave one dataset out (real data stays on the laptop) | `reports/results/step4b_gpu_real_<dataset>.json` |
| `step4b_gpu.py report` | Merges 9 Dec CPU results + GPU results; winners; nested leave-one-dataset-out estimate | `reports/results/step4b_final.json` |
| `bw/model/fm_models.py` | Model wrappers (copied from phase25_newmodels.py), MiniRocket features, GRU | - |

Options: `--task`, `--debug` (every 10th person), `--skip m1,m2`, `--ag-time`, `--fake` (code test only, stand-in models). Cache: `data/interim/step4b_gpu/` (a stopped run resumes). `data/interim/step4b_gpu/codetest_features_4b_every10th_fixed.parquet` is a synthetic copy used only for the cloud code test; it can be deleted.

### Step 3e-3g: synthetic v1.7 (10 Dec 2026; docs/OPEN_ITEMS.md A1-A3, docs/STEP6_SUPPORT_EVIDENCE.md)
| Script | What it does | Output |
|---|---|---|
| `step3e_femstate_sorebreasts.py` | fem-state (real, aggregates only): sore breasts and cramps none/mild/strong by cycle window; within-person links | `reports/results/step3e_femstate_sorebreasts.json` |
| `step3f_calibrate_v1_7.py` | SYNTHETIC: persistence of cramps / sore breasts and their same-day link, grid search to match step3e | `reports/results/step3f_calibrate_v1_7.json` |
| `step3g_generate_v1_7.py` | Generates v1.7 fixed + randomised (parquet, csv, run_info with sha256 of generator, settings and both inputs) | `data/synthetic/v1_7_fixed/`, `v1_7_random/` |
| `step3h_freeze_v1_7.py` | Freezes v1.7 (sha256 of generator, settings, inputs, data) before training | `data/synthetic/v1_7_*/FROZEN.json` |
| `bw/synth/generator_v1_7.py`, `settings_v1_7.yaml` | v1.6 + cycle symptoms + medication x cycle ON + support layer; separate random stream (seed + 2) | - |

### Step 4c: checks with known truth (synthetic v1.7)
| Script | What it does | Output |
|---|---|---|
| `step4c_checks.py [v1_7_fixed]` | Q6 context links (true vs false links), Q5 medication x cycle (found vs false), symptom trends (spike-in test), bench people | `reports/results/step4c_checks_v1_7_fixed.json` |
| `step4d_importance.py all` | B3: which inputs drive each winner. Permutation importance by input group (AUROC lost when shuffled): Q1a / Q1b real (leave one dataset out), Q2 GRU and Q4 stack (synthetic v1.7, validation people); Q3 logistic weights | `reports/results/step4d_importance.json`, `reports/figures/step4d_importance.png` |

