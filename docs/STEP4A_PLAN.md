# Step 4a: question search on real data (plan fixed 9 Dec 2026, before results)

**Goal:** find, on real data, which self-rated symptoms can be forecast, how far ahead and from what, and how symptoms move together; then confirm the winners once on held-out people. Synthetic data is not used here (it only holds what we put in).

## Data

| Dataset | People | Ratings used (turned so higher = worse) | Watch / other inputs |
|---|---|---|---|
| fem-state | 62 | 11 symptoms + mood composite | Fitbit; cycle phase, days since period |
| PMData | 16 | fatigue, mood, stress, readiness, sleep quality, overall | Fitbit |
| LifeSnaps | 71 | sad, tense, tired, happy, rested, alert, overall | Fitbit |
| IFH | 24 | PANAS negative/positive, upset, nervous, irritable, attentive, alert, determined, overall | Fitbit |
| HRV + sleep diary | 49 | sleep latency, time awake, wake-ups, sleep efficiency, sleep length (diary) | wrist HR, HRV, steps, light |
| OpenMHC | 437 | happiness, overall | Apple Watch |
| RELAX | 31 | overall | HR, HRV |
| Finnish (new) | 39 | lonely, connected, positive, negative (0–10) | Oura ring (incl. time to fall asleep, wake-ups, breathing rate); phone screen time |

Finnish loader: `scripts/step4a_load_finnish.py` (reads the zip in place). Cleaning: 'isolate' dropped (wording not in the release; it correlates +0.35 with 'connected', so its direction is unknown); activity minutes set missing for 3 people with values above 1,440 per day; Oura row date taken as the sleep night's date (assumption).

## Rules (fixed before running)

| Item | Rule |
|---|---|
| Hard event per symptom | Her worst 20% of her previous 28 days (≥ 10 rated days) and above their median. Overall score also: worst 30% / 28 days; worst 20% / 14 days |
| When | Now (evening, without today's ratings; watch: last night + earlier days), +1, +2, +3 days, any of the next 3 days |
| Inputs | Watch, check-in history, both |
| Models | Logistic (C = 0.1), LightGBM (200 trees, rate 0.05, 15 leaves); no tuning |
| Baseline | Her latest rating vs her own previous 28 days ("like today") |
| Split | People 50/50 per dataset, seed 20261209: A = search (5 person folds), B = confirm (once) |
| Testable | ≥ 8 people in A with both outcomes, ≥ 50 events |
| Winner on A | AUROC ≥ 0.60, gain over baseline with person-bootstrap 95% CI > 0, BH q < 0.05 across all tests |
| Confirmed | Gain over baseline on B with 95% CI > 0 |
| Then | Ali judges fit with the app and the story |

Symptom network: within-person correlation of every rating pair, same day and today → tomorrow; person bootstrap; BH; clusters at same-day r ≥ 0.40 (composites left out).

## Scripts and outputs

| Script | Output |
|---|---|
| `step4a_load_finnish.py` | `data/interim/daily_finnish.parquet`, `reports/results/step4a_finnish_loaded.json` |
| `step4a_question_search.py <dataset>`, then `select`, then `confirm` | `step4a_search_<dataset>.csv`, `step4a_search_all.csv` (every test, losers too), `step4a_winners.json`, `step4a_confirmed.csv` |
| `step4a_symptom_network.py <dataset>`, then `combine` | `step4a_network_<dataset>.csv`, `step4a_network_all.csv`, `step4a_network_clusters.json` |

## Known limits

- PMData halves have 8 people: just testable, weak.
- fem-state contains some imputed symptom values (column `sym_imputed_share`); next-day links there are checked against this before use.
- Restless, sensory overload and reminder response time are in no real dataset: they stay paper-based.

## Amendment (9 Dec 2026, before the confirmation half was touched)

The first full run gave 282 winners, with baseline AUROCs below 0.5. Cause: a bug in this step's baseline, which counted tied ratings as "lower than today", so on 0/1 scales (fem-state symptoms, LifeSnaps feelings) her usual, symptom-free day got the highest risk. The baseline now uses the project's existing function (`bw/model/features.py` `_past_pct`, ties count as not lower), the same one behind every earlier result. The models' predictions are unchanged (checked: identical AUROCs on PMData); only the baseline and the comparisons change. The first run is kept in `reports/results/step4a_v1_rulebug/` and the whole search is rerun. No rule above was changed.

## Amendment 2 (9 Dec 2026, before the confirmation half was touched)

The rerun with the fixed baseline gave 0 winners, and three design flaws showed:

1. **Models lacked the baseline's information.** The check-in inputs were only z-scores, which work badly on 0/1 and 1–5 scales, so models mostly lost to the baseline (median gain −0.06). Now each rating also gives the baseline's ingredients as inputs (today's percentile vs her last 28 days, hard today, her past hard-day rate), as the earlier project models did. Check on LifeSnaps: median gain with check-in inputs +0.007 → +0.050; watch-only unchanged (−0.08).
2. **The significance test could not pass.** With 300 bootstrap draws the smallest p-value was 1/301, which cannot pass the BH correction across ~1,500 tests. p-values now come from the bootstrap spread (normal approximation).
3. **Yes/no ratings are inputs only, not targets.** On a 0/1 scale "her worst 20%" only exists while she has mostly answered the other way, so a model can learn the rule itself (LifeSnaps "happy" reached AUROC 0.94; the shuffle test showed no leak, per-person 0.91 → 0.53, but the target is degenerate). Affected: the six LifeSnaps feelings and the diary wake-ups.

Added: a **leak test** for every winner (her outcome days shuffled within person; a winner fails if the shuffled per-person AUROC stays ≥ 0.60), run before confirmation. Runs kept: `reports/results/step4a_v2_nobaselineinputs/`, `step4a_v3_tests/`. The winner rules themselves are unchanged.
