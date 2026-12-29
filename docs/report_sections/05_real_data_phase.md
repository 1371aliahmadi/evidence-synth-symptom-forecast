## 5. Part 1: the real-data phase (November 2026, phases 1-17)

Before any synthetic data existed, every idea was tested on real public datasets (section 7). This phase set the design of the app; its detailed report is `docs/archive/FULL_PROJECT_REPORT_v1_4.md` (sections A1-A17, Part B). Result files named there under `outputs/results/` are now in `reports/results/` (folder move, 8 Dec).

### 5.1 Main findings

| # | Question | Result (real data) | Source file | What it changed |
|---|---|---|---|---|
| 1 | Can check-in + watch forecast a hard day tomorrow for one person? | Small but real signal: per-person AUROC 0.542 (PMData, 15 people, p = 0.03), 0.543 (LifeSnaps, 43, p = 0.014), 0.612 (OpenMHC, 296, p < 0.0001); walk-forward test | `phase4d_v14_summary.csv` | Forecast shown as "experimental", off by default |
| 2 | Where does the forecast come from? | From the check-in: check-in only 0.610 / 0.571 / 0.602 / 0.810 (PMData / LifeSnaps / OpenMHC / fem-state); watch only 0.462 / 0.522 / 0.518 / 0.479, never above guessing (p >= 0.29) | `phase14_ablation_summary.csv` | "The watch tracks rhythms, the check-in tracks feelings" |
| 3 | Does the watch alone tell how a day feels? | No: same-day watch-only AUROC 0.44-0.58, mostly not significant | `phase4d_v14_summary.csv` | No "mood from the watch" feature |
| 4 | Is the next 3-7 days easier to forecast? | Only where ratings drift slowly: OpenMHC R2 skill 0.227 (tomorrow) -> 0.296 (7 days); PMData, LifeSnaps n.s. | `phase4e_trend_summary.csv` | Q1b (next 3 days) kept as a second target |
| 5 | What does the watch measure well? | Rhythms: one week ranks usual bedtime (r = 0.81) and sleep length (0.72) like the next month; within-person links with mood about 0.1 or none | `phase10_*` | Watch used for sleep, activity, heart rate, cycle |
| 6 | What does the cycle do to the body? (fem-state, 42 women) | Second half vs first half: resting HR +2.5 bpm (79% of women), HRV -4.6 ms (85%), wrist temperature +0.14 °C (67%); mood score 0.00 SD (p = 0.73); cramps +0.29 SD, sore breasts +0.48 SD | `phase13_phase_effects.csv` | App explains body changes by cycle phase ("cycle-adjusted usual") |
| 7 | Can the watch tell the cycle phase? | First vs second half: watch 0.74 per-woman AUROC; calendar (period log) 0.998 | `phase13_phase_detection.json` | Use the period log, not watch-based phase detection |
| 8 | Does the cycle improve the hard-day forecast? (fem-state, fresh entries, 40 women) | No: cycle-blind 0.772, + calendar 0.761 (p = 0.005), + personal cycle map 0.773 (p = 0.96) | `phase13_forecast_fresh.csv` | Cycle-aware forecast only for women whose own data show a pattern (personal map) |
| 9 | Cycle simulation (SIMULATED, 300 women) | Cycle information helps only women with a cycle effect, mainly a strong one: 15% react strongly 0.704 -> 0.746; women without an effect 0.626-0.632 in every variant; calendar phase almost as good as true phase (0.771 vs 0.783) | `phase8c_cycle_v2_SIMULATED.csv` | Personal cycle map instead of one model for all |
| 10 | Other conditions from the watch (OpenMHC, between people) | Gain over age + sex: sleep disorder +0.086 [0.037, 0.131] (946 people), low life satisfaction +0.055; none for heart disease | `phase11_conditions_openmhc.csv` | Sleep-health view in the doctor report |
| 11 | Health flags ("worth checking with a doctor") | C-PASS port identical to the R reference for 20 of 20 women; medication heart-rate check: 5.5% false alarms, finds +8 bpm in 93.1% (OpenMHC, 161 people); FIGO irregular-cycle flag 26.4% -> 14.2% with the robust rule (Creighton, 409 women) | `phase12_flags_validation.json`, `phase12_cpass_check.csv` | Flags in the doctor PDF (research prototype) |
| 12 | ADHD self-check (HYPERAKTIV, 76-96 adults) | Questionnaires work, the watch does not: ASRS + WURS AUROC 0.819 [0.707, 0.904] (76 people with all measures) and 0.838 [0.752, 0.910] (94 people with both totals); watch only 0.367 | `phase15_screening_hyperaktiv.json`, `phase15b_screening_app_model.json` | Q12 = questionnaire totals; watch context only |

Number note: Q12 has two AUROCs because the samples differ (76 people with questionnaires + attention test + wrist data vs 94 with both questionnaire totals). The app model uses the 94-person fit (`models/screening_hyperaktiv.joblib`).

### 5.2 Figures from this phase

![Fixed vs rolling hard-day cut-off](../../reports/figures/phase4d_fixed_vs_rolling.png)
*Figure 5.1. Per-person forecast results with a fixed vs a rolling hard-day cut-off (`scripts/phase4d_v14.py`).*

![Around the period start, fem-state](../../reports/figures/phase13_around_period_fresh.png)
*Figure 5.2. Symptoms and watch signals around the period start, fem-state, fresh entries only (`scripts/phase13_femstate.py`).*

![Cycle simulation](../../reports/figures/phase8_simulation.png)
*Figure 5.3. SIMULATED: first cycle simulation, cycle-blind vs cycle-aware baseline (`scripts/phase8_simulation.py`; the later version v2 with women who differ is `scripts/phase8c_cycle_v2.py`, results in the table above, row 9).*

### 5.3 What carried forward

1. The forecast is an evening forecast from her own check-in; the watch adds context, not prediction.
2. The cycle is clearly visible in the body signals but only weakly in mood on average; women differ, so the app uses her own cycle map.
3. The ADHD self-check is questionnaire-based.
4. No open dataset combines ADHD + cycle + Apple Watch + daily ratings (step 1b). This gap led to the synthetic data (section 8).

Data caveat (fem-state): the uploader states no source or ethics approval; 38.6% of days repeat all 11 symptoms from the day before (probably carried over), so every fem-state result was rerun on fresh entries only; phase labels look calendar-based. Ali decided to use it while mcPHASES access is pending (audit register B).
