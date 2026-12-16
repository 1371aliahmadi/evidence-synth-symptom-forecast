# Step 4a results: question search on real data (9 Dec 2026)

Plan, rules and both amendments: `docs/STEP4A_PLAN.md`. Every run: `docs/EXPERIMENT_LOG.md`. Every test, losers included: `reports/results/step4a_search_all.csv`.

**Search (half A):** 1,368 tests on 8 real datasets (102 not testable). 5 winners, all OpenMHC overall mood from check-in history; all 5 pass the leak test (shuffled per-person AUROC 0.49–0.53).

**Confirmation (half B, run once):** all 5 confirmed.

| Forecast (OpenMHC, 217–218 new people) | Model | "Like today" rule | Gain (95% CI) | Per-person median |
|---|---|---|---|---|
| Hard day tomorrow (worst 30% of her last 28 days) | 0.714 | 0.672 | +0.041 (+0.022 to +0.060) | 0.555 |
| Hard day in the next 3 days (worst 30%) | 0.694 | 0.653 | +0.040 (+0.028 to +0.051) | 0.472 |
| Hard day in the next 3 days (worst 20%) | 0.685 | 0.644 | +0.041 (+0.028 to +0.053) | 0.486 |

("Right now" equals "tomorrow" from check-in history; OpenMHC happiness and overall score are the same rating.) The gain comes mostly from telling people apart, not from one person's day-to-day changes.

**Close but not significant after correction (pilot hypotheses, not findings):** fem-state fatigue tomorrow (0.82 vs 0.76), sore breasts in 2 days (0.90 vs 0.84), cramps in the next 3 days (0.84 vs 0.80).

**General lessons:** her own recent ratings are hard to beat; the watch alone loses almost everywhere (median gain −0.12), so it serves as context and reasons, not as the forecaster; cycle-related body symptoms are far more predictable than emotional ratings.

**Decisions (Ali, 9 Dec):** Q1 = tomorrow + any hard day in the next 3 days, shown as a risk level; Q2 = description, not a watch-based mood prediction; new exploratory question "Are period symptoms coming?" (not yet proven, for the pilot); Q6 uses the symptom-network links.
