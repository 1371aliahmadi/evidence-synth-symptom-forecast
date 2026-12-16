# Brain Weather: master report

**A personalised, cycle-aware wearable system for understanding daily wellbeing in women with ADHD**
ECDF Berlin x Charité hackathon, November-December 2026. Author: Ali Ahmadi (MSc Data Science, BHT Berlin).
Version: 10 December 2026 (draft; importance results and app screens to be added).

Reading rules: every number comes from a result file in `reports/results/` (named in the text) or from a cited paper; results on synthetic data are labelled SYNTHETIC; real datasets are reported only as aggregates; "(not read in full)" marks papers read only as abstracts; open items are marked open. Earlier reports (v1 to v1.4) are in `docs/archive/`.

---

## 1. Summary

**What we built.** An app concept (Apple Watch + a short evening check-in + period and medication log) that answers 13 questions for women with ADHD, a doctor report, and the evidence behind each part: tests on 6 real public datasets plus HYPERAKTIV, and a synthetic data generator (v1.7: 2,000 women + 1,000 men x 180 days) built from 143 sourced settings to test the questions no public dataset can answer.

**Main results**

| Question | Best model | Result | Meaning |
|---|---|---|---|
| Q1a hard day tomorrow (real, 6 datasets) | TabPFN v3 | +0.027 AUROC over "tomorrow like today" (nested +0.025); better on 4 of 6 datasets | A small, consistent gain; the forecast comes from her own check-ins |
| Q1b hard day in the next 3 days (real) | Stack of 4 models | +0.020 (nested +0.013); 1 of 6 datasets | Weaker; a simple logistic model is as good within noise |
| Watch alone (real) | - | Near chance for how a day feels | The watch tracks rhythms (sleep, activity, heart, cycle), not feelings |
| Q2 illness signals (SYNTHETIC) | GRU, 28 days | AUROC 0.803 vs 0.588 for a resting-HR rule | Promising, but no real illness labels |
| Q3 cycle pattern (SYNTHETIC) | Logistic | 43% of built-in patterns found, 1.9% false | Show a pattern only when the test finds one |
| Q4 PMDD hint (SYNTHETIC) | Stack | AUROC 0.909 | Doctor report only |
| Q5 medication x cycle, Q6 context links (SYNTHETIC checks) | - | Not detectable per person within 6 months | Doctor-report topics, "possible, not proven" |
| Trend cards (SYNTHETIC check) | - | Clear check-in changes found in about 40% within 2 weeks, <= 2.6% false alarms | Trend cards work for clear changes |
| Q12 ADHD self-check (real, HYPERAKTIV) | Logistic, ASRS + WURS | AUROC 0.819 (76 adults) | Questionnaires work; wrist data did not help |
| Synthetic -> real transfer | - | Synthetic-trained models lose to the rule on real data | Synthetic data test methods; real data train the forecast |

**Support (Q7, Q8).** 17 suggestions are listed with their papers, plus 8 untested timing ideas (section 11). Short actions (slow breathing, music, short exercise, white/pink noise for focus) help for minutes, not for the whole day; heat and regular exercise have good evidence for period pain and PMS; several popular ideas (quiet break, body doubling, medication reminders) have little or no evidence.

**Main limits.** No real dataset combines ADHD, the cycle, a watch and daily ratings; real gains are small; per-person effects (cycle-linked medication loss, context links, which support works) need longer data. Next: export with golden tests and FHIR (step 5), simulator, presentation, and a pilot study in women with ADHD.

---

## 2. Aim and background

**Event.** ECDF Berlin hackathon with Charité (kick-off in November 2026). Two student groups joined to work on one project for Charité: a model that uses wearable data (e.g. Apple Watch) to follow ADHD-related states, and an app that suggests support. The challenge was open; ADHD in women is our own choice of use case (not a topic set by Charité; corrected after the audit, `docs/AUDIT_REGISTER_2026-12-08.md`, B).

**Hackathon brief (day 1):** neurodivergence x hormones; track, predict or measure; suggest music and breathing; corrections by the user; run on the phone; consent, then anonymised data to a research server.

**Our aim.** Help women with ADHD understand and plan around day-to-day changes, especially around the menstrual cycle, and give clinicians a clear longitudinal picture, using an Apple Watch and a short daily check-in. The system describes and forecasts *states* (hard days, illness signals, cycle patterns); it does not diagnose ADHD (diagnostic software would be at least class IIa under EU MDR Rule 11; archive report A13).

**Why women and the cycle.** Daily ADHD symptoms vary mostly within the person (about 85-90% of the variance; Roberts, Eisenlohr-Moul and Martel 2018), symptoms can rise at two points of the cycle and women differ (same paper), and premenstrual problems are more common in women with ADHD: provisional PMDD 31% (self-reported ADHD) and 41% (ADHD by ASRS) vs 10% without ADHD in 715 UK women aged 18-34 (Broughton et al. 2025, Br J Psychiatry 226:410-417). A 2026 preprint found robust cyclical change in 54% (95% CI 44-64%) of 87 naturally cycling adults with ADHD (Eisenlohr-Moul et al. 2026, medRxiv, not peer-reviewed). No open dataset combines ADHD + cycle + Apple Watch + daily ratings (section 6), so the project combined real public data with synthetic data built from published numbers.

**Use.** Research use only; no clinical use.

---

## 3. The app's questions (Q1-Q13)

The question list is fixed in `bw/questions.py` (9 Dec 2026); `tests/run_all.py` (check 7) fails if a question's data are missing from the newest synthetic version without being listed as a known gap.

| # | Question (user view) | Data | How it is answered | Tested on | Result (section) |
|---|---|---|---|---|---|
| Q1a | Will tomorrow be a hard day? | Check-ins, watch, cycle | Model, risk level | Real (6 datasets) + synthetic | 10.1 |
| Q1b | Any hard day in the next 3 days? | Same | Model | Real + synthetic | 10.1 |
| Q2 | How am I now (today vs my usual; am I getting ill?) | Resting HR, wrist temperature, respiratory rate | Description + illness model | Synthetic only (no real illness labels) | 10.2 |
| Q3 | Does my cycle affect my ADHD? | Period log, check-ins | Personal pattern test + logistic | Synthetic + fem-state | 10.3 |
| Q4 | Premenstrual (PMDD-like) pattern? | Period log, check-ins | Model; doctor report only | Synthetic (+ C-PASS rule on real diaries) | 10.3 |
| Q5 | Is my medication weaker in part of my cycle? | Medication log, period log | Doctor-report topic (no model) | Synthetic check | 10.4 |
| Q6 | What comes with my harder days? | Pain, caffeine, overwhelm, sleep, illness, stress | Per-person comparison | Synthetic check | 10.4 |
| Q7 | What can I do now? | Support suggestions | Suggestions with evidence tags | Literature | 11 |
| Q8 | Which support works for me? | Suggestions, follow-through, ratings | Randomised suggestions; decided at the simulator step | Not yet tested (optional check 6b) | 11 |
| Q9 | Was the forecast right? | "Was today harder than usual?", "doesn't fit" button | Corrections stored with each warning | Design | 12 |
| Q10 | What should my doctor know? | All of the above | Doctor PDF | App test (Streamlit) | 12 |
| Q11 | Share anonymously with research | FHIR export | Consent, de-identification, FHIR | Schema-checked; official HL7 check planned (step 5) | 12 |
| Q12 | ADHD self-check (not medical advice) | ASRS + WURS totals | Logistic, re-scaled to her setting | Real (HYPERAKTIV) | 10.5 |
| Q13 | Are period symptoms coming? (exploratory) | Period log, cramps, sore breasts, energy | Forecast (pilot hypothesis) | fem-state (real), synthetic v1.7 | 10.5 |

**How the list developed** (audit register E; it changed often, which the report states openly):

| When | List |
|---|---|
| 5 Nov, concept | 6 solutions: 1-3 day forecast, overwhelm warning, body-responsive music, fidget sensor, medication wear-off, clinician report |
| 9 Nov, proposal / 22 Nov draft to Charité | Forecast difficult days 1-3 days ahead; adaptive music, haptic breathing, break prompts (bandit); clinician report; FHIR export |
| 23 Nov, data map | 7 data questions (watch features, stress vs workout, baseline time, forecast, cycle, ADHD vs depression, which support works) |
| 30 Nov, report | 13 tested questions |
| 2-4 Dec, synthetic spec / benchmark / pilot | 5, then 4 (hard tomorrow, cycle pattern, ill today, PMDD flag) |
| 8-9 Dec, symptom map | 7 core + 4 bonus, then the current 13 (Q13 added in step 4a) |

---

## 4. Project timeline

![Project flow](../reports/figures/report/fig_flow.png)
*Figure 4.1. How the parts fit together (`scripts/report_figures.py`).*

| Dates (2026) | Phase | Main output |
|---|---|---|
| 5-9 Nov | Concept and proposal | Concept doc; project proposal |
| Nov (phases 1-9) | Real data: loaders, baselines, first forecasts, cycle, ADHD checks, stress vs workout, simulation, Streamlit app | Reports v1 -> v1.3 (`docs/archive/`) |
| 25 Nov | Report v1.4: fairer testing (walk-forward), rolling cut-off, randomised support test | `docs/archive/FULL_PROJECT_REPORT_v1_4.md` |
| 28 Nov | fem-state cycle data, forecast ablation, ADHD screening (HYPERAKTIV), app v1.5 (tap test, doctor PDF pages) | Archive A14-A17 |
| late Nov - 3 Dec | Attention tests, IFH Affect, personal cycle pattern test, synthetic data v1.0 -> v1.5 calibrated against real data (phases 18-22), first model benchmarks incl. foundation models (phases 23, 25), update slides | Archive A18-A20; synthetic spec (document) |
| 4 Dec | Pilot study proposal (master thesis) | document |
| 7-8 Dec | Gap review, full audit of the chat and docs; symptom map; step plan 1-9 | `docs/AUDIT_REGISTER_2026-12-08.md`, `docs/STEP1_RESEARCH.md`, `docs/STEP2_GAP_AUDIT.md` |
| 8-9 Dec | Step 3: synthetic v1.6 (men, new items and signals, domain randomisation), frozen before training | `docs/STEP3A_SETTINGS.md`, `docs/STEP3C_REALISM.md` |
| 9 Dec | Step 4a: question search on real data (1,368 tests); step 4b: model comparison (CPU) | `docs/STEP4A_RESULTS.md`, `docs/STEP4B_RESULTS.md` |
| 9-10 Dec | Step 6 evidence search (support); synthetic v1.7 (cramps, sore breasts, medication x cycle, support layer); GPU / foundation models and hybrids; checks with known truth; importance | `docs/STEP6_*`, `reports/results/step4b_final.json`, `step4c_*`, `step4d_*` |
| next | Step 5 export (golden tests, demo people, FHIR + HL7 validator), step 8 simulator, step 9 presentation | `docs/OPEN_ITEMS.md` |

---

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

![Fixed vs rolling hard-day cut-off](../reports/figures/phase4d_fixed_vs_rolling.png)
*Figure 5.1. Per-person forecast results with a fixed vs a rolling hard-day cut-off (`scripts/phase4d_v14.py`).*

![Around the period start, fem-state](../reports/figures/phase13_around_period_fresh.png)
*Figure 5.2. Symptoms and watch signals around the period start, fem-state, fresh entries only (`scripts/phase13_femstate.py`).*

![Cycle simulation](../reports/figures/phase8_simulation.png)
*Figure 5.3. SIMULATED: first cycle simulation, cycle-blind vs cycle-aware baseline (`scripts/phase8_simulation.py`; the later version v2 with women who differ is `scripts/phase8c_cycle_v2.py`, results in the table above, row 9).*

### 5.3 What carried forward

1. The forecast is an evening forecast from her own check-in; the watch adds context, not prediction.
2. The cycle is clearly visible in the body signals but only weakly in mood on average; women differ, so the app uses her own cycle map.
3. The ADHD self-check is questionnaire-based.
4. No open dataset combines ADHD + cycle + Apple Watch + daily ratings (step 1b). This gap led to the synthetic data (section 8).

Data caveat (fem-state): the uploader states no source or ethics approval; 38.6% of days repeat all 11 symptoms from the day before (probably carried over), so every fem-state result was rerun on fresh entries only; phase labels look calendar-based. Ali decided to use it while mcPHASES access is pending (audit register B).

---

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

---

## 7. Data

Rule: licensed raw data stay on Ali's laptop and are processed there; only aggregates leave it, never raw rows, and no real data go to cloud language models. OpenMHC and PhysioNet data are personal copies: no sharing of raw data or links, no re-identification, no clinical use. Keys and tokens are never pasted into chats (two exposures happened and must be rotated; section 13).

### 7.1 Real datasets used for the forecast (Q1), step 4b

People and rows = labelled rows used in the leave-one-dataset-out test (`reports/results/step4b_gpu_real_<dataset>.json`, task "tomorrow").

| Dataset | People (rows) | Device | Labels | Licence / access |
|---|---|---|---|---|
| PMData (Simula) | 16 (1,556) | Fitbit Versa 2 | Mood, stress, fatigue, readiness, sleep quality | Simula terms |
| LifeSnaps (Zenodo) | 43 (1,692) | Fitbit Sense | Sad, tense, tired, happy, rested, alert | CC BY 4.0 |
| IFH Affect (UC Irvine students 2020) | 21 (3,323) | Oura ring | PANAS (0-100 sliders) | CC0 |
| OpenMHC (MyHeart Counts, hourly table) | 435 (7,958) | Apple Watch + iPhone | Happiness 0-10 | Research-only data use agreement, personal copy |
| fem-state ("CycleBench", Hugging Face) | 43 (2,714) | Fitbit | 11 symptoms 0-6, cycle phase | openrail tag; provenance unknown (section 5.3) |
| RELAX | 29 (439) | HR, HRV | Overall rating | - |

### 7.2 Other real data

| Dataset | Use | Notes |
|---|---|---|
| HYPERAKTIV (Simula) | Q12 ADHD self-check; ADHD vs other patients | 51 ADHD / 52 clinical controls; ASRS, WURS, CPT-II, actigraphy; research / education |
| Depresjon (Simula) | Depression confounder | 23 / 32 |
| MPIS (Potsdam / HPI) | Cycle symptoms | 36 women x 60 days; 304 real diary days |
| Creighton cycle lengths (Utah) | Cycle simulation, FIGO flag | 581 women, 3,144 cycles (other files: 3,324; to reconcile, audit register B) |
| cpass PMDD_data | C-PASS port, measured cycle effect (risk ratio 3.7) | 20 people, 518 days |
| Induced stress and exercise (PhysioNet) | Stress vs workout | 36 subjects |
| HRV + sleep diary (Sci Data 2025); Finnish loneliness (Dryad) | Step 1c correlation map, step 4a search | 49 and 39 adults |
| menstruationdata.csv | Cycle SD, FIGO flag | 198 women |

Downloaded, not used: WESAD, MMASH, Sleep-Accel, Fuller, OBF-Psychiatric (duplicates HYPERAKTIV and Depresjon). Pending: mcPHASES, CovIdentify, GLOBEM (PhysioNet credentialing). Checked and not used: ExtraSensory, BALLADEER, CAPTURE-24, TILES-2018, K-EmoPhone and others (archive Part B 4.4).

### 7.3 How datasets are combined

No row merging across datasets. Each dataset becomes the same daily table (resting HR, HRV, sleep, sleep onset, efficiency, steps, active and sedentary minutes, night temperature + labels). Signals are within-person z-scores against the previous 28 days (past only). Each dataset's ratings become a person-relative "badness" score; a hard day = her worst 20% of the previous 28 rated days and above her median (rolling cut-off since v1.4). Models are tested by leaving one whole dataset out.

---

## 8. Synthetic data (all results here are SYNTHETIC: not real people)

### 8.1 Why and how

No public dataset has women with ADHD + cycle + watch + daily check-ins (section 6.4). The generator builds such people from published numbers and from measurements in our real datasets, so that every question (Q1-Q13) can be tested where the true answer is known. Each person has hidden daily states (a mood-like state, illness, cycle windows, medication) that drive the watch signals and the 1-5 check-in answers through measurement noise, missing days and check-in formats.

Every setting carries a source tag. In v1.7 (143 settings, Appendix A2 generated by `scripts/report_settings_table.py`): Ours 65 (measured in our real data), Lit 35 (+ 9 mixed Lit tags), Design 10, Calibrated 7, Axis 7, Assume 8 (no source; varied across a range and, where a link is guessed, also run at 0).

| Part | Main settings (source) |
|---|---|
| People | 2,000 women + 1,000 men (500 with ADHD, 500 without), 180 days, seed 20261209 (Design) |
| ADHD and medication | ADHD share 0.5 in training (realistic variant 4.49%, Song et al. 2021); medicated 48% (Betzler et al. 2026); methylphenidate 92% of medicated (Grimmsmann and Himmel 2021); inattentive type 45% (HYPERAKTIV, Ours) |
| Cycle | Contraception shares (BZgA 2023); cyclical responders 54% of women with ADHD (Eisenlohr-Moul 2026 preprint), 0% without (fem-state: 0 of 29 women, Ours); windows menstrual 43% / luteal 35% / peri-ovulatory 22% (same preprint); PMDD 31% with ADHD vs 9.8% without (Broughton 2025) |
| Body signals | Resting HR, HRV, sleep, steps, wrist temperature levels and spreads from our real data (Ours); luteal rise resting HR +2.5 bpm, HRV lower, temperature +0.14 °C (fem-state, Ours); respiratory rate, walking HR, stand time from OpenMHC (Ours) |
| ADHD effects | Restless/impulsive +0.96 SD (Adler et al. 2019, US ASRS norms), combined +1.65 / inattentive +0.12 (Corominas-Roso 2015); sensory overload +1.17 SD (Jurek 2025); sleep spread x1.34 / onset x1.19 / efficiency x1.15 (Denyer 2025); sleep latency +0.8 SD (Díaz-Román 2018); reminder delay x1.64 (Sankesara 2025) |
| Illness | Resting HR, temperature, HRV effects; respiratory rate +0.7 of her own SD on days -1 to +5 (Natarajan et al. 2021, COVID-19, Fitbit) |
| Questionnaires | ASRS-18 and WURS by group from HYPERAKTIV quartiles (Ours) |
| Cramps and sore breasts (v1.7) | Hidden day-to-day levels with cycle timing from fem-state (Ours, `scripts/step3e_femstate_sorebreasts.py`), calibrated in `scripts/step3f_calibrate_v1_7.py` |
| Medication x cycle (v1.7) | Cyclical responders lose medication relief in their window: 0.5, range 0.25-0.75 (de Jong 2023 case series, weak evidence) |
| Support layer (v1.7) | App suggests a random action on 50% of days; follow-through Beta mean 0.53 (Lachowicz 2026: 52.99% of 1,404 prompts); general benefit 0.20 SD; specific effects and evening carry-over 0.2 (assumption) (section 11, `docs/STEP6_SUPPORT_EVIDENCE.md`) |

Short quotes behind key settings (Appendix C has more):
- Domain randomisation: "With enough variability in the simulator, the real world may appear to the model as just another variation" (Tobin et al. 2017, abstract).
- Follow-through: "Participants in the experimental condition were prompted to engage in SPB as a JITAI a total of n = 1404 times, with a mean compliance rate of 52.99% (n = 744)." (Lachowicz et al. 2026, p. 585).
- Breathing ceiling: "the random-effects meta-analysis (k = 12) displayed a small-medium but significant post-intervention between-group ES, g = − 0.35 [95% CI − 0.55, − 0.14]" (Fincham et al. 2023).
- Sex difference: "women scored significantly lower than men in the domain of inattention" (Young et al. 2024, text).

### 8.2 Versions

| Version (date) | What changed | Why |
|---|---|---|
| v1.0-v1.1 (late Nov) | First generator from the synthetic data specification | Test questions where no real data exist |
| v1.2 (phase 21) | 17 of 36 "Assume" settings replaced by values from our real data | Fewer guesses |
| v1.3 (3 Dec, phase 22) | More settings from our data and papers | Realism |
| v1.4 (3 Dec) | ASRS-6, dose effect on bedtime and colour-word test removed (no source); partial items made experiment axes | Only sourced effects |
| v1.5 (3 Dec, frozen) | Weekly rhythm; truth gets a rating-based hard day | Benchmark for step 4 (first version) |
| v1.6 (9 Dec, frozen before training) | 1,000 men; restless/impulsive and sensory overload items; sleep latency, wake-ups, respiratory rate, walking HR, stand time, noise; reminder delay; check-in formats (70 / 20 / 10%); domain randomisation (fixed and randomised versions) | Gap audit (step 2): areas with no data |
| v1.7 (10 Dec, frozen, **main version**) | Cramps (remodelled) and sore breasts with cycle timing and persistence; medication x cycle switched on; support actions with person-specific effects | Questions Q5, Q7, Q8, Q13 had no test data (gap found 9 Dec, `docs/OPEN_ITEMS.md` A1-A3) |

With the new v1.7 effects switched off, v1.7 reproduces v1.6 exactly except the remodelled cramps item (`tests/run_all.py` check 8). Fingerprints (sha256) of generator, settings and data are in `data/synthetic/v1_7_fixed/FROZEN.json`; any change needs a new version and a full rerun. v1.6 results are kept as history.

### 8.3 Is it realistic? (checks against real data)

| Check | Synthetic | Real | Source |
|---|---|---|---|
| Old signals vs real ranges (16 checks) | v1.6 fixed 0 off; randomised 1 off (temperature 7-day r 0.03 vs 0.05-0.12) | - | `step3c_realism_summary.csv` |
| Respiratory rate, women: level / between SD / within SD / day-to-day r | 16.8 / 2.58 / 1.84 / 0.23 | 16.7 / 2.59 / 1.82 / 0.22 (OpenMHC) | same |
| Walking HR, women | 102.5 / 12.2 / 11.3 / 0.17 | 102.2 / 12.4 / 11.2 / 0.16 | same |
| Luteal minus rest (natural cycle) | Resting HR +2.65 bpm; temperature +0.19 °C | +2.5 bpm; +0.14 °C (fem-state) | same |
| Check-in rate | 0.61 of days | 0.59-0.75 | same |
| Largest within-person watch <-> rating link | 0.11 | 0.22 (step 1c) | same |
| Rating <-> rating link (restless) | 0.32 | 0.31-0.37 (phase 21) | same |
| Restless ADHD gap after calibration | 0.92 SD | 0.96 (target from papers) | `step3d_calibrate_v1_6.json` |
| Cramps: day-to-day r (v1.7) | 0.681 | 0.699 (fem-state target) | `step3f_calibrate_v1_7.json` |
| Sore breasts: day-to-day r | 0.829 | 0.849 | same |
| Cramps with sore breasts, same day | 0.257 | 0.253 | same |
| Sore breasts today -> cramps tomorrow | 0.218 | 0.223 | same |
| Strong sore breasts in the week before the period | 10.3% | 10.2% (fem-state) | `step3e_femstate_sorebreasts.json` |
| Hard-day rate | 26.6% (v1.7) | 26.5% (v1.6) | v1.7 sanity check |
| Suggestions followed | 53.3% | 53% (Lachowicz 2026) | v1.7 sanity check |

Known limits: steps (about 10,400) and sleep (about 450 min) sit inside the range of our datasets, not at OpenMHC's level; the restless and overload answers needed calibration (5 answer steps shrink a continuous effect by 15-25%); support carry-over (0.2) and several links are assumptions; men's depression and anxiety shares are copied from women's (Assume).

---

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

---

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

![Q1 real](../reports/figures/report/fig_q1_real.png)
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

![Checks](../reports/figures/report/fig_checks.png)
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

![Importance](../reports/figures/step4d_importance.png)
*Figure 10.3. AUROC lost when one input group is shuffled (`scripts/step4d_importance.py`, `reports/results/step4d_importance.json`; real data: held-out datasets, dots = 6 datasets; synthetic: validation people, dots = repeats). Q3 panel: logistic weights per 1 SD.*

| Question (model) | Most important input group (AUROC lost) | Everything else |
|---|---|---|
| Q1a tomorrow (TabPFN v3, real, 6 datasets) | Check-in answers, today and past days: 0.178 | Each other group <= 0.002 (heart, sleep, steps, temperature, cycle, weekday) |
| Q1b next 3 days (stack, real) | Check-in answers: 0.134 | Each other group <= 0.001 |
| Q2 illness (GRU, SYNTHETIC v1.7, AUROC 0.772 on 10,000 validation windows) | Heart and breathing 0.088, wrist temperature 0.059, movement 0.040, sleep 0.031 | Check-in answers 0.012; the rest about 0 |
| Q4 PMDD hint (stack, SYNTHETIC, validation AUROC 0.912) | App's pattern test 0.132, cycle profile 0.113 | ADHD / questionnaires 0.017; single strongest input: pattern-test difference 0.070, then "harder on days 4-8" 0.041 |
| Q3 cycle pattern (logistic, SYNTHETIC) | Largest weight: ADHD (2.97 per SD) | Pattern-test difference 0.69, harder in period days 1-3 0.63 |

Reading: the real forecast relies almost entirely on her own check-ins; the watch signals add nothing measurable to it, as in the November ablation (section 5). The watch matters where the body changes: the illness check uses heart, breathing and temperature. The Q3 weight on ADHD is a property of the synthetic data (cyclical responders were generated only among women with ADHD, 54% vs 0%), not a finding. TabICL v2 is not fully reproducible between runs (max difference 0.10-0.12, Spearman 0.98-0.99); TabPFN v3, AutoGluon, LightGBM and the GRU are (max difference < 0.001).

---

## 11. Support suggestions (Q7, Q8)

### 11.1 What the evidence says overall

Short self-guided actions improve mood or stress in the minutes after they are done, by small amounts; evidence that any of them changes a whole day is thin. In a just-in-time trial of 80 adults with raised anxiety, 2-minute slow-breathing exercises lowered anxiety from just before to just after each exercise, but there was no effect at the next daily-life assessment, and the authors conclude that the effects on anxiety "do not persist over time" (Lachowicz et al. 2026, p. 590). Most of a breathing exercise's benefit may not come from the breathing pattern itself: slow breathing lowered stress no more than the same guided exercise at a normal pace (Fincham et al. 2023b, 400 adults). Only one study (music, 20 people) was done in adults with diagnosed ADHD. Full review: `docs/STEP6_SUPPORT_EVIDENCE.md`; verbatim quotes: Appendix C.

Use (Ali, 10 Dec): every suggestion is listed here with its papers; which ones the app shows is decided at the simulator (step 8) and presentation (step 9). Provisional shortlist (Ali, 10 Dec 06:03): slow breathing, music, short exercise, focus sprint ("try it"); quiet break only when she asks.

### 11.2 All suggestions, tagged with their evidence

#### In the moment (helps for minutes)

| Suggestion | What the evidence shows | Who was studied | Source |
|---|---|---|---|
| Slow breathing, 5 min | Stress down g = -0.35 over weeks; within a session anxiety -3.0 points (STAI); effect gone at the next daily-life check | Adults, mostly women, no ADHD selection | [Fincham 2023](https://doi.org/10.1038/s41598-022-27247-y); [Balban 2023](https://doi.org/10.1016/j.xcrm.2022.100895); [Lachowicz 2026](https://doi.org/10.1007/s10484-025-09760-8) |
| Mindfulness, 5 min | ADHD symptoms better over 6-13 weeks (SMD 0.48), mood not clearly; within a session anxiety -3.95 points | Adults with ADHD (meta-analysis); adults (session trial) | [Kim 2025](https://doi.org/10.1097/MD.0000000000044308); [Balban 2023](https://doi.org/10.1016/j.xcrm.2022.100895) |
| Music, 10 min | Sadness down d = 0.22, hopelessness d = 0.29; silence made mood worse | 20 adults with ADHD (pilot) | [Zimmermann 2019](https://doi.org/10.3389/fpsyg.2019.01104) |
| Short exercise, 20 min | More vigor (partial eta2 = .17) and motivation for about 45 min; attention unchanged | 32 young men with ADHD symptoms | [Fritz 2016](https://doi.org/10.1249/MSS.0000000000000864) |
| White or pink noise while working (NEW) | Task performance up g = 0.25 (95% CI 0.14-0.36; 13 studies, 335 people), GRADE moderate; but performance DOWN in people without ADHD (g = -0.21) | Children, adolescents, young adults with ADHD or ADHD symptoms | [Nigg 2024](https://doi.org/10.1016/j.jaac.2023.12.014) |
| Focus sprint (timed work + break) | Mixed: one study positive (concentration d = 0.47), one null, one negative; no ADHD studies | Students | [Biwer 2023](https://doi.org/10.1111/bjep.12593); [Smits 2025](https://doi.org/10.3390/bs15070861) |

#### For the cycle (NEW)

| Suggestion | What the evidence shows | Who was studied | Source |
|---|---|---|---|
| Heat patch or heating pad for cramps | Period pain down: pooled g = 0.73 (4 trials, 639 women); better than painkillers in 2 trials (SMD -0.72); patches at about 39-40 °C for 8-12 h | Women with period pain (no ADHD selection) | [Jo 2018](https://doi.org/10.1038/s41598-018-34303-z); [Armour 2019](https://doi.org/10.1186/s12906-019-2433-8) |
| Gentle stretching / low-intensity exercise on most days | Period pain down (g = 2.2 over 5 trials, very mixed, I2 = 97%); exercise was not done during the period itself in several trials | Women with period pain | [Armour 2019](https://doi.org/10.1186/s12906-019-2433-8); [Armour 2019, Cochrane](https://doi.org/10.1002/14651858.CD004142.pub4) (not read in full) |
| Regular exercise for PMS (3 x per week, 8-12 weeks) | PMS symptoms down (SMD -1.08), psychological symptoms down (SMD -1.67); low-quality trials, I2 = 87% | Women with PMS | [Pearce 2020](https://doi.org/10.3399/bjgpopen20X101032) |

#### Over weeks (not same-day)

| Suggestion | What the evidence shows | Who was studied | Source |
|---|---|---|---|
| Morning light, 30 min | Sleep timing about 30-57 min earlier after 2 weeks; open pilot, no placebo | 19 adults with ADHD | [Fargason 2017](https://doi.org/10.1016/j.jpsychires.2017.03.004) |
| Sleep and body-clock programme (NEW; therapy, 6 sessions) | Better sleep than sleep-hygiene advice | 88 outpatients with depression, attention deficit disorder or bipolar disorder | [Kragh 2025](https://doi.org/10.1111/jsr.70088) |
| CBT skills in an app, 8 weeks (NEW) | Inattentive symptoms better than waitlist (eta2 = .15); functioning not | 154 adults with ADHD | [Antshel 2025](https://doi.org/10.1177/10870547251384462) (not read in full) |
| Planning skills, 6 sessions (NEW) | Only inattention improved vs waitlist | 58 students with ADHD | [Van der Oord 2018](https://doi.org/10.1177/1087054718787033) (not read in full) |

#### Weak or no evidence

| Suggestion | Evidence | Source |
|---|---|---|
| Quiet break | No study found; silence lowered mood in adults with ADHD | [Zimmermann 2019](https://doi.org/10.3389/fpsyg.2019.01104) |
| Walk in a park / nature | Better concentration after a 20-min park walk, but only 17 children | [Faber Taylor 2009](https://doi.org/10.1177/1087054708323000) (not read in full) |
| Medication reminders in an app | No effect on how regularly adults with ADHD took their medication (73 adults, 3 months) | [Carvalho 2023](https://doi.org/10.1192/j.eurpsy.2023.2422) |
| Body doubling (working next to someone) | No study found in the PubMed search | - |

### 11.3 New ideas (10 Dec; NOT tested anywhere; each would be labelled "idea" in the app and report)

These combine the app's own predictions (Q1-Q13) with the actions in part A, so the suggestion comes at the right time. Only the timing is new; the action itself keeps the evidence (or lack of it) from part A.

1. Plan around her hard window: when Q3 found her personal cycle pattern, the day before that window starts: "Your harder days may start tomorrow. Move a demanding task earlier?"
2. Evening prep after a "hard tomorrow" forecast (Q1a): "Tomorrow may be harder. Pick ONE small first step for the morning tonight."
3. Heat pad reminder on likely cramp days: cramps persist from day to day (Q13, v1.7: lag-1 0.68), so after a cramp day: "Cramps often continue tomorrow; heat helped many women."
4. Noise overload: when the watch's noise level is high and she logs sensory overload: suggest pink noise / headphones or leaving the room (noise evidence is for task performance, not overload).
5. Getting-ill warning (Q2): "Your body signals look like the start of an illness; plan a lighter day."
6. Sleep drift: when her sleep onset drifts later over 2 weeks (trend card): suggest morning light (part A).
7. Two-minute start: on days she logs trouble starting tasks: "Start the task for only 2 minutes." (no study found)
8. Doctor report prompt: when Q4 (PMDD hint) or Q5 (medication x cycle) shows something, suggest bringing the report to her doctor, not a self-help action.

### 11.4 How support is built into synthetic v1.7 (for testing only)

| Setting | Value | Source |
|---|---|---|
| Suggestion days | 50%, action picked at random (micro-randomised) | Design (Klasnja 2015) |
| Follow-through | Beta, mean 0.53, SD 0.20 between people | Lachowicz 2026 (52.99% of 1,404 prompts); SD Assume |
| General benefit of any guided action | N(0.20, 0.10) SD | Fincham 2023b; Schwerdtfeger 2025 (not read in full); size Assume |
| Specific effects (SD) | Breathing 0.2, mindfulness 0.2, music 0.05, movement 0.2 (+2,000 steps), focus sprint 0.3 on focus / task-start answers only, quiet break 0 (decoy) | Fincham 2023; Balban 2023; Zimmermann 2019; Fritz 2016; Biwer 2023 |
| Spread between people | Coefficient of variation 1 (some people get none or a small negative effect) | I2 42-83% in the meta-analyses; Assume |
| Evening carry-over | 20% of the momentary effect (0-50% in the randomised data) | Assumption, based on Lachowicz 2026 (no carry-over) |
| Morning light | Sleep onset -0.5 h x min(1, uses in 14 days / 10) | Fargason 2017 |

Whether the app can learn which action helps *her* (Q8) is untested; with about 12 completed tries per action in 6 months and an evening effect of about 0.08 SD, it is expected to be hard (optional check 6b, decided at step 8).

---

## 12. App concept and doctor report (concept, not a finished product)

**Built and tested so far:** a Streamlit reference app (`app_reference/streamlit_app.py`, `report_pdf.py`, tap test and colour-word test components), tested headless with Streamlit AppTest (no errors); iOS development paused (not included here); a FHIR exporter (`bw/fhir_export.py`, schema-checked; official HL7 validation planned in step 5).

**App concept screens:** design canvas "Brain Weather app concept: 12 questions and 10 symptom areas" (9 Dec 2026, design canvas). It shows 12 questions; Q13 (period symptoms) was added afterwards. Each screen names the questions it answers (Q1-Q12) and the symptom areas it covers (A1-A10). Numbers on the screens are demo values (marked [risk level], [illness model], [new item] where no tested value exists yet).

![App concept screens](../reports/figures/app/fig_app_screens.png)
*Figure 12.1. App concept, 7 screens: 1 Today, 2 Evening check-in, 3 My cycle, 4 Support, 5 Insights, 6 Doctor and research, 7 Sign-up and self-check (CONCEPT, not built; rendered from Ali's export of the design canvas, 10 Dec; single screens in `reports/figures/app/screen_1-7.png`).*

| Part | What the user sees | Basis |
|---|---|---|
| Today vs your usual | Last night's sleep, resting HR, steps vs her last 28 days; cycle day; cycle-adjusted usual (luteal rise +2.5 bpm, -4.6 ms HRV, fem-state) | Sections 5, 7 |
| Daily check-in | Mood, calm, energy, focus, starting tasks, overwhelm (1-5), restless/impulsive, sensory overload; medication; bleeding; "Was today harder than a usual day?" | Sections 3, 8 |
| Forecast (Q1) | Risk level for tomorrow / next 3 days; experimental, gated to her own riskiest days; "This doesn't fit how I feel" button | Section 10.1 |
| Body signals (Q2) | "Body signals above your usual" (illness model experimental) | Section 10.2 |
| Cycle (Q3, Q4, Q13) | Personal pattern only when the statistical test finds one; PMDD hint in the doctor report only | Section 10.3 |
| Support (Q7, Q8) | Randomised suggestions (50% none), rating 2-4 h later; list from section 11 | Section 11 |
| Doctor report (Q10) | PDF: check-ins over time, medication, data completeness, check-ins by cycle day, health flags (C-PASS, FIGO cycles, heart rate after dose change, sleep, blood pressure, PHQ-8 / GAD-7), screening totals, tap tests, watch context | Archive A6, A13, A17 |
| Research sharing (Q11) | Consent, de-identification, FHIR export | Step 5 |

![Doctor report preview](../reports/figures/pdf_preview_v14-1.png)
*Figure 12.2. Doctor PDF, first page (app v1.4 preview, synthetic person).*

Regulation: no diagnostic claims (software informing diagnosis would be at least class IIa under EU MDR Rule 11); GDPR special-category data; ethics route via Charité or BHT for a pilot. Licences: ASRS v1.1 6-question screener free if unaltered with copyright notice; ASRS-18 needs a licence (NYU); WURS licence not found, so the app asks only for totals; TabPFN v3 is research-only.

---

## 13. Limits, mistakes and fixes

### 13.1 Limits of the results

- **Synthetic is not real.** Q2-Q6 and Q13 results on synthetic data show what the methods can find when the built-in effects are true; they do not show that the effects exist in real women with ADHD. Several settings are assumptions (8 "Assume" settings, support carry-over 0.2).
- **Small real effects.** The best real forecast gains +0.027 AUROC over "like today"; per person, forecasts stay modest (per-person AUROC 0.56-0.76).
- **No real ADHD + cycle + watch data.** The real forecast datasets are general-population or student samples; fem-state has unknown provenance and carried-over entries.
- **Short histories.** Per-person tests (Q3, Q5, Q6, Q8) need more than 6 months for small effects.
- **Q12** may be circular (questionnaires informed the diagnosis) and uses clinic controls.

### 13.2 Mistakes found and their status (internal audit, 8 Dec, and later)

| Mistake | Status |
|---|---|
| Hidden illness truth used as a Q1 feature | Fixed: whitelist + guard; effect <= 0.002 |
| Apple basal energy / VO2max (computed from age, sex, weight) leaked into condition models | Fixed: removed |
| v1 had no validation set; thresholds on training predictions | Fixed in v1.1 |
| Fixed hard-day cut-off and last-20% test made forecasts look below chance (v1.3) | Fixed in v1.4 (rolling cut-off, walk-forward) |
| Support reward counted only tried suggestions | Fixed in v1.4 (intention-to-treat, randomised) |
| Debug runs overwrote final answers; Windows V1/v1 folder clash | Fixed (`_debug`, `V1_weak`) |
| "ADHD is a challenge set by Charité"; literature overstated in the concept doc; watch AUC > 0.80 claim | Fixed in the proposal and this report; **old concept doc not corrected (open D3)** |
| Number drift (ASRS+WURS 0.82 vs 0.84; Creighton 3,144 vs 3,324 cycles) | Explained here (different samples / files); Creighton still to reconcile |
| `environment.yml` missing | **Open (D2)** |
| Overwhelm item runs the other way in v1.5/v1.6 (higher = less overwhelmed) | **Labels to fix in report and app (D5)** |
| Noise-annoyance unit (Zhang 2020) unconfirmed | Used only as an upper bound (D4) |

---

## 14. Reproducibility

Rule: every number comes from a saved script that can be rerun. Environment: conda env `bw2` (Windows, GPU), `cd /d C:\BHT_Semster3\Hackathon\brain_weather`. Tests: `python tests/run_all.py` (frozen fingerprints, question coverage, v1.7 = v1.6 with effects off).

| Result | Command | Output | Run by |
|---|---|---|---|
| Synthetic v1.7 (fixed + randomised) | `python scripts/step3g_generate_v1_7.py`, then `step3h_freeze_v1_7.py` | `data/synthetic/v1_7_*`, `FROZEN.json` | Ali |
| Features and CPU models (synthetic) | `python scripts/step4b_features.py v1_7_fixed`, `step4b_synth_models.py v1_7_fixed`, `step4b_cycle_pmdd.py synth v1_7_fixed` | `reports/results/step4b_synth_v1_7_fixed.json`, `step4b_cycle_pmdd_v1_7_fixed.json` | Ali |
| CPU models (real) | `python scripts/step4b_real.py ...` | `step4b_real_<dataset>.json` | Ali |
| GPU models, hybrids | `python scripts/step4b_gpu.py synth v1_7_fixed`, `synth v1_7_random`, `real <dataset>` (6x) | `step4b_gpu_synth_*.json`, `step4b_gpu_real_*.json` | Ali |
| Final winners | `python scripts/step4b_gpu.py report` | `step4b_final.json` | Ali |
| Checks with known truth | `python scripts/step4c_checks.py v1_7_fixed` | `step4c_checks_v1_7_fixed.json` | Ali |
| Importance | `python scripts/step4d_importance.py all` | `step4d_importance.json`, `reports/figures/step4d_importance.png` | Ali (running 10 Dec) |
| Report figures | `python scripts/report_figures.py` | `reports/figures/report/*.png` | rerun needed |
| Settings appendix | `python scripts/report_settings_table.py` | `docs/report_sections/A2_synthetic_settings.md` | rerun needed |
| Earlier inline numbers | 7 `repro_*` / `phase17*` scripts | `docs/REPRODUCIBILITY.md` (all reproduced; one count corrected) | Laptop, 9 Dec |

---

## 15. Next steps

| Step | What | Status |
|---|---|---|
| 5 | Export: final model files, golden tests (saved inputs + expected outputs), demo people, FHIR export + official HL7 validator | After this report (Ali, 10 Dec) |
| 8 | App simulator (web page replaying synthetic people with the real models); final support list; decide "learn hers" (Q8) | Planned |
| 9 | Presentation (evidence with page numbers and screenshots) | Planned |
| Pilot | 15-30 naturally cycling women with ADHD, Apple Watch, 3 cycles or more, check-in + bleeding + medication; micro-randomised support test; ethics via Charité or BHT (pilot proposal, 4 Dec; size to be calculated) | Proposal |
| Data | mcPHASES, CovIdentify, GLOBEM (PhysioNet credentialing); outreach emails drafted, not sent | Waiting |
| Housekeeping | Rotate keys (D1), `environment.yml` (D2), fix old docs (D3), overwhelm label direction (D5), delete code-test files (D7) | Open |

---

## Appendices

- **A2. Every synthetic setting and its source:** below (generated).
- **A3. Experiment log:** `docs/EXPERIMENT_LOG.md`.
- **C. Evidence quotes:** below (verbatim, with page or section and DOI).

### Glossary

| Term | Meaning |
|---|---|
| AUROC | Chance that a random hard day gets a higher score than a random normal day (0.5 = chance, 1 = perfect) |
| Per-person AUROC | AUROC within each person, then the median across people |
| "Like today" | Baseline: tomorrow will be as hard as today (or as her past hard-day rate) |
| Leave one dataset out | Train on 5 real datasets, test on the 6th; nested = also choose the model without the 6th |
| Bench people | Synthetic people kept apart and scored once at the end |
| Hard day | Her worst 20% of the previous 28 rated days and above her median |
| SYNTHETIC | Generated people, not real; settings from papers and real aggregates |
| Permutation importance | Accuracy lost when one input group is shuffled |
| FHIR | Health-data exchange standard (HL7) |

---

## Appendix A2. Every setting of synthetic v1.7 and its source

Generated by `scripts/report_settings_table.py` from `bw/synth/settings_v1_7.yaml` (143 settings). Tags: Lit = published number; Ours = measured in our real datasets; Calibrated = tuned so a synthetic statistic matches real data; Design = our decision; Axis = unknown, varied across versions; Assume = no source, varied across the range in brackets.

| Tag | Settings |
|---|---|
| Ours | 65 |
| Lit | 35 |
| Design | 10 |
| Assume | 8 |
| Axis | 7 |
| Calibrated | 7 |
| Lit + Assume | 3 |
| Lit (partial) | 2 |
| Lit / Assume | 2 |
| Lit + Ours | 1 |
| Lit (conflict) | 1 |
| Lit (qualitative) + Assume | 1 |
| Ours + Design | 1 |

| Group | Setting | Value | Range | Tag | Source / note |
|---|---|---|---|---|---|
| run | n_women | 2000 |  | Design | spec section 2 |
| run | n_men | 1000 |  | Design | v1.6 (Ali, 8 Dec): 500 with ADHD, 500 without; dropped if results for men are poor |
| run | n_days | 180 |  | Design | about 6 cycles; power check main report 5.10 |
| run | seed | 20261203 |  | Design |  |
| population | adhd_share | 0.5 |  | Design | balanced for training; realistic variant V4 = 0.045: persistent adult ADHD in women 4.49% (95% CI 2.72-6.66), Song et al. 2021 J Glob Health 11:04009 |
| population | medicated_share_adhd | 0.48 | [0.38, 0.6] | Lit | Betzler et al. 2026 Dtsch Arztebl Int 123:275-80 (German statutory insurance 2017-2023): 2023 adults with diagnosed ADHD 38.0% drugs only + 10.0% drugs plus psychotherapy; no split by sex |
| population | stimulant_share_of_medicated | 0.92 |  | Lit | Grimmsmann & Himmel 2021 (Eur J Clin Pharmacol), German practices 2018: methylphenidate 91% of adults prescribed ADHD drugs; rest mostly atomoxetine |
| population | inattentive_share_adhd | 0.45 |  | Ours | HYPERAKTIV: ADD (inattentive) 23 of 51 adults with ADHD; phase 21 |
| population | contraception | {'none': 0.622, 'pill': 0.245, 'hormonal_iud': 0.0665, 'copper_iud': 0.0665} |  | Lit | BZgA 2023 full report: women who contracept use the pill 35%, IUD 19% (copper or hormonal, not split); 70% of sexually active adults 18-49 contracept (men and women) -> pill 0.245, IUD 0.133; hormonal vs copper split not reported: experiment axis, variants all hormonal / all copper |
| population | responder_share_adhd | 0.54 | [0.44, 0.64] | Lit | Eisenlohr-Moul et al. 2026 preprint, 95% CI 44-64% |
| population | responder_share_no_adhd | 0.0 | [0.0, 0.1] | Ours | fem-state: personal mood pattern in 0 of 29 women (phase 17); 95% upper bound 0.10 used in a variant; PMDD (9.8%) is modelled separately |
| population | responder_window_probs | {'period_1_3': 0.43, 'week_before': 0.35, 'ovulatory': 0.22} |  | Lit | Eisenlohr-Moul et al. 2026 preprint, inattention peaks among cyclical people: menstrual 43%, luteal 35%, peri-ovulatory 22%; Zaritsky et al. (J Atten Disord): highest during menstruation |
| population | responder_effect_sd | [0.8, 2.0] |  | Lit | derived: preprint cross-validated cyclic R2 12-17% among cyclical people; a window effect covering ~15% of days needs about 1.1-1.3 SD for that; range kept wide (in-sample R2 51-52% would mean larger) |
| population | pmdd_share | {'adhd': 0.31, 'no_adhd': 0.098} |  | Lit | Broughton et al. 2025 (Br J Psychiatry, 715 UK women 18-34): provisional PMDD 31.4% self-reported ADHD, 41.1% ASRS-ADHD, 9.8% no ADHD; recall-based, likely higher than prospective diagnosis |
| population | depression_share | {'adhd': 0.5, 'no_adhd': 0.113} |  | Lit | Broughton et al. 2025: 77 of 102 (75%) women with self-reported ADHD had depression and/or anxiety; 0.50 + 0.50 independent gives 75% with either; split within ADHD Assume; no ADHD: 12-month unipolar depression in women 11.3% (Jacobi et al. 2014 Nervenarzt, DEGS1-MH, with 2016 erratum) |
| population | anxiety_share | {'adhd': 0.5, 'no_adhd': 0.214} |  | Lit | see depression_share; no ADHD: 12-month any anxiety disorder in women 21.4% (Jacobi et al. 2014, DEGS1-MH; includes specific phobias) |
| population | watch_has_temp_share | 0.6 | [0.0, 1.0] | Axis | no public share; OpenMHC export has no wrist temperature (0 of 1,293 users), so it cannot tell us; variant V6 runs 0 and 1 |
| questionnaires | asrs18 | {'adhd': [47.5, 11.0], 'no_adhd': [32.5, 14.0]} |  | Ours | ADHD quartiles 40/48/55, other patients 23/33/42; HYPERAKTIV controls are clinic patients, not the general population |
| questionnaires | wurs | {'adhd': [52.0, 20.0], 'no_adhd': [29.0, 17.0]} |  | Ours | ADHD quartiles 37/55/64, others 17/30/40 |
| baselines | rhr | [61.0, 7.0] |  | Ours | levels 53-68 bpm, between SD 6.0-7.8 |
| baselines | hrv_sdnn_median | 31.0 |  | Ours | OpenMHC Apple Watch SDNN level 31, between SD 20 |
| baselines | hrv_log_sd | 0.55 |  | Ours | gives between SD about 20 ms |
| baselines | rhr_hrv_person_corr | -0.5 | [-0.63, -0.15] | Ours | person-mean correlation: OpenMHC -0.15 (154), LifeSnaps -0.51 (39), IFH -0.63 (21), fem-state -0.54 (41); phase 21 |
| baselines | sleep_min | [430.0, 45.0] |  | Ours | levels 393-498, between SD 32-64 |
| baselines | onset_h | [0.0, 1.4] |  | Ours | levels -1.2 to +2.4 h, between SD 1.2-1.7 |
| baselines | sleep_eff | [91.0, 3.5] |  | Ours | levels 87-95, between SD 1.9-5.8 |
| baselines | steps_median | 7500.0 |  | Ours | levels 6,100-11,800, between SD 3,000-4,000 |
| baselines | steps_log_sd | 0.45 |  | Ours |  |
| within_person | rhr | [0.7, 2.3] |  | Ours | within SD 2.2-4.7, lag-1 r 0.45-0.87 |
| within_person | hrv_log | [0.3, 0.27] |  | Ours | within SD 8-11 ms at 31-66 ms, lag-1 0.17-0.42 |
| within_person | sleep_min | [0.0, 72.0] |  | Ours | within SD 67-90, lag-1 about 0 |
| within_person | onset_h | [0.2, 1.15] |  | Ours | within SD 1.4, lag-1 0.16-0.29 |
| within_person | sleep_eff | [0.05, 2.9] |  | Ours | within SD 2.5-5.1, lag-1 0.02-0.11 |
| within_person | steps_log | [0.2, 0.42] |  | Ours | within SD 2,800-4,700, lag-1 0.09-0.34 |
| within_person | temp | [0.25, 0.25] |  | Ours | within SD 0.27-0.63, lag-1 0.16-0.30 |
| weekend | sleep_min | 18.0 |  | Ours | +0.08 to +0.31 SD |
| weekend | onset_h | 0.45 |  | Ours | +0.11 to +0.67 SD |
| weekend | state | -0.12 |  | Ours | ratings 0.04-0.22 SD easier on weekends |
| cycle | cycle_len_mean | [29.0, 2.5] |  | Ours | median 29, 5-95% 23-37 (fem-state); Creighton mean 30.3 |
| cycle | cycle_len_sd | [1.5, 4.0] |  | Ours | uniform; within-woman SD 2.2 (Creighton) - 3.2 (fem-state) |
| cycle | period_len | [5.5, 1.0] |  | Ours | median 6, 5-95% 3-8 (fem-state) |
| cycle | luteal_days | [12.4, 2.1] |  | Lit + Ours | mean: Bull et al. 2019 (612,613 cycles) 12.4 days, SD 2.4 across cycles; between-woman SD 2.1 and within-woman SD 1.4 from fem-state luteal runs (160 runs, 42 women; phase 22). Within-woman variation not yet simulated (fixed per woman) |
| cycle | rhr_luteal_bpm | 2.5 |  | Ours | fem-state second vs first half; peak about 3 days before the period |
| cycle | rhr_luteal_between_sd | 3.0 |  | Ours | women differ: fem-state shows the rise in 79% of women, not all |
| cycle | rhr_luteal_curve | [0.96, 1.51, 1.92, 1.74, 1.61, 1.27, 1.46, 1.6, 1.01, 0.71, 0.53, 0.38, 0.05, -0.15] |  | Ours | fem-state mean RHR deviation (bpm) by days before the period, day 1 first; used as the shape of the luteal rise (scaled to mean 1); phase 22 |
| cycle | hrv_luteal_between_sd | 0.11 |  | Ours | fem-state per-woman HRV change, second vs first half: mean -5%, SD 11% between 39 women, lower in 82%; phase 21 |
| cycle | hrv_luteal_rel | -0.09 |  | Ours | fem-state -4.6 ms on about 50 ms RMSSD |
| cycle | temp_luteal_c | 0.2 | [0.14, 0.3] | Ours | fem-state +0.14; Maijala et al. 2019 about +0.30 (Lit) |
| adhd_effects | onset_shift_h | 0.5 | [0.0, 1.0] | Lit (conflict) | v1.6 (Ali, 8 Dec): 0.5 h, randomised 0-1.0 h, because Denyer et al. 2025 (BMC Psychiatry 25:294, Table 3) found mean wearable sleep onset 00:25 vs 00:23 (p = 0.68). v1.5 value 1.0 h: melatonin onset 1.5 h later in adults with ADHD vs controls (Van Veen et al. 2010 Biol Psychiatry, confirmed by Bijlenga 2013 and van Andel 2021, as cited in van der Ham et al. 2024); sleep onset taken as 2/3 of it (Assume); 78% have sleep-onset insomnia |
| adhd_effects | sleep_eff_shift | -2.4 |  | Lit | SMD -0.68 (Diaz-Roman 2018) x between SD 3.5 |
| adhd_effects | state_mean_shift | 0.0 |  | Lit | EMA study of 98 women (2021, doi 10.1186/s40479-021-00144-y): ADHD-only vs controls higher irritability, but group effects largely disappear after adjusting for depression and anxiety -> ADHD alone adds no level; comorbidity carries it |
| adhd_effects | state_noise_mult | 1.2 |  | Lit | applied to women with depression or anxiety, not ADHD alone: in an EMA study of 98 women (Borderline Personal Disord Emot Dysregul 2021, doi 10.1186/s40479-021-00144-y) ADHD showed more unstable sad/irritable/angry mood, but not after adjusting for depression and anxiety; size 1.2 Assume |
| adhd_effects | comorbid_depression_state | 0.4 | [0.0, 1.97] | Axis | bounds from Thompson et al. 2012 J Abnorm Psychol: current MDD vs controls momentary NA t(104)=10.06 -> d = 1.97 between people; women flagged here mostly not in a current episode (12-month 11.3% vs flag 50%) |
| adhd_effects | comorbid_anxiety_state | 0.3 | [0.0, 1.97] | Axis | no anxiety-specific EMA level found; same bounds as depression |
| adhd_effects | pmdd_week_before_state | 1.3 | [1.0, 1.7] | Ours | cpass PMDD data (20 people): premenstrual week minus post-menstrual week of the DRSP total = 1.32 of her own SD (IQR 1.04-1.68); phase 21 |
| medication | adherence | [0.75, 0.15] | [0.55, 0.9] | Lit (partial) | adults with ADHD on methylphenidate: proportion of days covered 55-58% (South African private medical-aid claims 2012-2016, 50 adults with F90; "Assessment of Potential Factors Influencing ADHD Drug Adherence: A Database Study", PMC12111139; women 53-65%); days covered counts supply and stops, so daily intake among women still taking it is higher (Assume) |
| medication | rhr_bpm_on_dose | 4.5 | [3.0, 6.0] | Lit | FDA methylphenidate label (Ritalin 2013): stimulants raise average heart rate about 3-6 bpm and blood pressure about 2-4 mmHg |
| medication | state_relief_on_dose | -0.5 | [-0.8, -0.35] | Lit (partial) | Cortese et al. 2018 Lancet Psychiatry, adults at 12 weeks vs placebo: methylphenidate SMD -0.49 (-0.64 to -0.35), amphetamines -0.79; used as taken-vs-skipped day effect (transfer is Assume) |
| medication | cycle_loss_in_window | 0.5 | [0.25, 0.75] | Lit (qualitative) + Assume | v1.7 ON (Ali, 9 Dec: v1.7 adds medication x cycle; replaces the 3 Dec OFF decision): share of the medication relief lost in her cyclical window (only cyclical responders). de Jong et al. 2023 Front Psychiatry (doi 10.3389/fpsyt.2023.1306194): 9 women on stimulants reported worse ADHD and mood symptoms premenstrually despite stable dosing; a 30-50% higher premenstrual dose helped all 9 (case series, no control group, no effect size). The size 0.5 is an assumption, varied 0.25-0.75 in the randomised data |
| medication | dose_changes_per_180d | 1.0 | [0.0, 2.0] | Axis | no rate found; variant runs 0 and 2 |
| links | state_ar_phi | 0.15 |  | Ours | calibrated so reported ratings' lag-1 r lands at 0.11-0.24 (v1 first run: 0.35 gave 0.39, too high) |
| links | rhr_hrv_within_log_per_bpm | -0.03 |  | Ours | same-day RHR~HRV r -0.23 to -0.73 within person (first run without it: -0.08) |
| links | steps_log_per_sd | -0.06 |  | Ours |  |
| links | sleep_min_per_sd | -6.0 |  | Ours |  |
| links | rhr_per_sd | 0.25 |  | Ours |  |
| watch_layer | wear_rate | [8.0, 1.1] |  | Ours | Beta(a,b), mean 0.88; watch missing 3-29% of days |
| watch_layer | wear_drop_hard_day | 0.02 |  | Ours | 0-3 points in real data |
| watch_layer | sleep_bias_min | 19.6 |  | Lit | Schyvens et al. 2025 (SLEEP Advances), Apple Watch Series 8 vs polysomnography: total sleep +19.6 min, sleep efficiency +4.4 points, wake after sleep onset -21.2 min (20-41 nights) |
| watch_layer | sleep_eff_bias | 4.4 |  | Lit | Schyvens et al. 2025 |
| watch_layer | night_wear | 0.87 | [0.41, 0.96] | Ours | share of worn days with sleep: PMData 0.96, LifeSnaps 0.87, OpenMHC Apple Watch 0.41 (charging at night); median of the three; phase 22 |
| watch_layer | sleep_err_sd_min | 29.6 |  | Lit | Schyvens et al. 2025: Apple Watch Series 8 total sleep limits of agreement -38.4 to +77.6 min -> SD 29.6 |
| watch_layer | hrv_readings_mean | 3.0 |  | Calibrated | with hrv_reading_noise_rel, sets the observed HRV day-to-day spread, which matches our real data (9-10 ms vs 8-11; phase 20) |
| watch_layer | hrv_reading_noise_rel | 0.15 |  | Calibrated | see hrv_readings_mean |
| checkin_layer | checkin_rate | [6.0, 2.0] |  | Ours | Beta(a,b), mean 0.75; real 59-75% of days; the ADHD preprint reports median 67% daily-survey completion |
| checkin_layer | decline_per_week | 0.01 | [0.0, 0.02] | Lit | Tonkin et al. 2023: about 1-2 points per week |
| checkin_layer | floor | 0.3 |  | Ours | lowest 30-day check-in rate per person, 10th percentile: PMData 0.23, IFH 0.35 (phase 22) |
| checkin_layer | skip_after_hard | 0.05 |  | Ours | 0-6 points more skips after hard days |
| checkin_layer | streak_keep | 0.15 |  | Ours | missed check-ins come in runs: P(check-in / yesterday yes) = rate + 0.15 |
| checkin_layer | restart_factor | 0.5 |  | Ours | P(check-in / yesterday skipped) = rate x 0.5 (0.35 gave a 53% overall rate, below the real 59-75%); real: no rating after a normal day only 7-22% |
| checkin_layer | narrow_scale_share | 0.125 |  | Ours | PMData: 2 of 16 people never use 1 or 5 on mood, stress, fatigue (phase 22) |
| checkin_layer | decline_sd_between | 0.008 |  | Ours | SD of personal check-in slopes per week: PMData 0.0097, IFH 0.0074 (phase 22) |
| checkin_layer | caffeine_habit | [0.2, 0.6, 0.2] |  | Axis | share with habit none / 1-2 drinks / 3+; no German women-only figure read; variants shift it |
| checkin_layer | copy_yesterday | [1.0, 9.0] |  | Ours | Beta(a,b), mean 0.10; real 0-33% |
| checkin_layer | item_noise_sd | 0.95 |  | Ours | calibrated so items correlate like real daily items within person (/r/ 0.31 PMData, 0.36-0.37 IFH PANAS; phase 21); 0.55 gave 0.59, too coherent |
| checkin_layer | hard_self_answer_rate | 0.7 | [0.5, 1.0] | Axis | new app question: no data until real users |
| checkin_layer | hard_self_flip | 0.15 | [0.0, 0.3] | Axis | new app question: no data until real users |
| tests | test_day_rate | 0.15 |  | Design | how often the app asks for a test |
| tests | sart_omission | {'base': 0.006, 'adhd': 0.009, 'per_state_sd': 0.003} |  | Ours | HYPERAKTIV CPT-II (respond to all but X, like our tap test): omissions median 1.55% ADHD (50) vs 0.62% other patients (49); per_state Assume |
| tests | sart_commission | {'base': 0.33, 'adhd': 0.24, 'per_state_sd': 0.03} |  | Ours | HYPERAKTIV CPT-II commissions median 57% ADHD vs 33% other patients (IQR 42-72 vs 22-47); per_state Assume |
| tests | sart_rt_sd_ms | {'base': 92.0, 'adhd': 23.0, 'per_state_sd': 6.0} |  | Ours | HYPERAKTIV CPT-II: hit-time SE x sqrt(hits) = 92 ms other patients, 115 ms ADHD (phase 22); per_state Assume |
| activity | active_per_1000_steps | 7.35 |  | Ours | within-person slope of active minutes on steps: PMData 7.8, LifeSnaps 6.9 min per 1,000 steps (phase 22) |
| activity | active_noise_min | 25.0 |  | Ours | residual SD: PMData 26.7, LifeSnaps 23.6 min |
| activity | sedentary_offset_min | 160.0 |  | Calibrated | sets mean sedentary minutes near the real 714-803 (PMData, LifeSnaps) |
| pain |  | {'period_days_1_3': {'strong': 0.318, 'mild': 0.032}, 'days_4_8': {'strong': 0.186, 'mild': 0.018}, 'other': {'strong': 0.163, 'mild': 0.01}} |  | Ours |  |
| weekly_rhythm |  | {'state': 0.05, 'rhr': 0.2, 'hrv': 0.1, 'sleep_min': 0.09, 'onset_h': 0.17, 'sleep_eff': 0.04, 'steps': 0.15, 'temp': 0.07} |  | Calibrated | set so the 7-day r matches real data (phase 19 lag-7 r: RHR 0.14-0.35, HRV 0.08-0.19, sleep 0.06-0.14, bedtime 0.14-0.24, efficiency 0.02-0.07, steps 0.09-0.26, temperature 0.05-0.12, rating -0.02 to 0.11); v1.5 |
| men | adhd_share | 0.5 |  | Design | balanced like the women; realistic: persistent adult ADHD men 4.99% vs women 4.49%, P = 0.70 (Song et al. 2021 J Glob Health 11:04009, Table 1) |
| men | rhr_bpm | -2.0 |  | Ours | men minus women: OpenMHC 60.4 vs 62.3, LifeSnaps 65.1 vs 66.9 (step3a_aggregates.json); women higher in all age brackets (Quer et al. 2020 PLoS ONE, PMC7001906) |
| men | hrv_sdnn_rel | 0.08 |  | Ours | OpenMHC SDNN 34.8 vs 32.1 (+8%); LifeSnaps RMSSD +25% |
| men | sleep_min | -13.0 |  | Ours | OpenMHC 497 vs 511, LifeSnaps 387 vs 400 |
| men | inattention_items_sd_adhd | 0.17 |  | Lit | men with ADHD higher inattention: female - male SMD -0.17 (-0.28 to -0.07) (Young et al. 2024 Psychol Med 54(14):3763, PMC11578919); applied to focus and task_start items |
| men | restless_sd_no_adhd | 0.47 |  | Lit | general population ASRS-6 hyperactivity/impulsivity men 2.97 vs women 2.19, d = 0.47 (Oerbeck et al. 2019 J Atten Disord 23(1):3-11, Table 2); within ADHD no sex difference (Young 2024) |
| men | depression_share | {'adhd': 0.35, 'no_adhd': 0.051} |  | Lit | no ADHD: 12-month unipolar depression men 5.1% (Jacobi et al. 2014 Nervenarzt 85:77, DEGS1-MH, 2016 erratum Tab. 1; same table as the women's 11.3%); ADHD: women's 0.50 x men/women ratio 0.70 within ADHD (registry MDD 20.3% vs 28.8%, Solberg et al. 2018 Acta Psychiatr Scand 137(3):176, Table 3); scripts/step3a_paper_arithmetic.py |
| men | anxiety_share | {'adhd': 0.34, 'no_adhd': 0.093} |  | Lit | no ADHD: 12-month any anxiety disorder men 9.3% (Jacobi 2014, erratum Tab. 1); ADHD: women's 0.50 x ratio 0.69 (registry anxiety 18.2% vs 26.3%, Solberg 2018, Table 3); scripts/step3a_paper_arithmetic.py |
| sleep_adhd | spread_mult | {'sleep_min': 1.34, 'onset_h': 1.19, 'sleep_eff': 1.15} |  | Lit | ADHD night-to-night SD vs without: duration 1.55 vs 1.16 h, onset 2.03 vs 1.71 h, efficiency 4.23 vs 3.67% (Denyer et al. 2025 BMC Psychiatry 25:294, Table 4) |
| sleep_adhd | latency_min | [17.0, 26.0] |  | Lit | mean, SD per night: Apple Watch value in 29 healthy adults (PSG 15, SD 23) (Robbins et al. 2024 Sensors 24(20):6532, Table 4); gamma distribution |
| sleep_adhd | latency_adhd_sd | 0.8 | [0.46, 1.14] | Lit | actigraphy sleep onset latency SMD 0.80 (0.46-1.14), k = 4 (Diaz-Roman, Mitchell, Cortese 2018 Neurosci Biobehav Rev 89:61-71, Table 3); 0.80 x 26 = +21 min |
| sleep_adhd | wakeups | [1.9, 2.3] |  | Lit | mean, SD per night: Verily Study Watch value (PSG 2.17, SD 1.96) (Saeb et al. 2024 Front Sleep 3:1481878, Table 3); negative binomial |
| sleep_adhd | wakeups_adhd_sd | 0.0 | [0.0, 0.5] | Lit / Assume | objective awakenings not different (PSG); self-reported more, SMD 0.56 (Diaz-Roman 2018, Table 2) |
| new_signals | resp_rate | {'female': [16.74, 2.59, 1.82, 0.22], 'male': [16.16, 2.7, 1.53, 0.26]} |  | Ours | breaths/min during sleep; 133 / 390 people; within-person r with RHR 0.12 |
| new_signals | resp_rhr_within_r | 0.12 |  | Ours | OpenMHC women 0.115, men 0.12 |
| new_signals | resp_illness_sd | 0.7 |  | Lit | nocturnal respiratory rate, symptomatic COVID-19, per-person Cohen's d mean +0.70 (SD 1.2), days -1 to +5 from symptom onset, Fitbit (Natarajan et al. 2021 npj Digit Med 4:136) |
| new_signals | walking_hr | {'female': [102.2, 12.42, 11.23, 0.16], 'male': [96.8, 11.53, 10.75, 0.16]} |  | Ours | bpm; 289 / 822 people |
| new_signals | walking_rhr_within_r | 0.25 |  | Ours | OpenMHC women 0.254, men 0.24 |
| new_signals | stand_time | {'female': [1.54, 0.64, 0.77, 0.24], 'male': [1.91, 0.72, 0.89, 0.25]} |  | Ours | per day, in the units of the OpenMHC daily release (values about 1-2; read as hours); 284 / 811 people; r with RHR 0.06-0.08 (not modelled) |
| new_signals | noise_dba | [71.9, 6.0] |  | Lit | mean daily 8-h average Lex8h 71.9 dBA (Apple Hearing Study update, 28 Oct 2020, Univ. Michigan); between-person SD 6 dB (Jorgensen, Tufts, Skoe 2025 J Acoust Soc Am 157(2):1483); no sex difference (Design) |
| new_signals | noise_icc | 0.25 | [0.25, 0.5] | Lit | fixed person share of daily noise: ICC 0.25 (Jorgensen 2025); between-visit r 0.51 (Flamme et al. 2012 Int J Audiol 51(S1):S3) |
| new_items | restless_icc | 0.1 |  | Lit | hyperactive/impulsive symptoms 10% stable between-person variance, ICC = .10; no cycle phase effect (Roberts, Eisenlohr-Moul, Martel 2018 Psychoneuroendocrinology 88:105) |
| new_items | restless_state_link | 0.4 | [0.3, 0.7] | Assume | no source found; lowered from 0.5 (Ali, 9 Dec) because the rating vs overall-rating r was 0.40, above the real within-person inter-item r 0.31-0.37 (step3c_realism_checks) |
| new_items | restless_adhd_sd | {'combined': 1.65, 'inattentive': 0.12} |  | Lit | ADHD vs no ADHD on the 8 ASRS hyperactivity/impulsivity items: d 0.89-1.16, median 0.96 (Adler et al. 2019 Int J Clin Pract 73:e13260, Table 3; d computed by us); combined vs inattentive CAARS hyperactivity gap 1.53 SD (Corominas-Roso et al. 2015 Int J Neuropsychopharmacol 18(9):pyv027, Table 2); with 45% inattentive the ADHD average is 0.96 |
| new_items | restless_adhd_scale | 1.0 | [0.83, 1.3] | Lit / Assume | multiplies restless_adhd_sd; range gives an ADHD average of 0.8-1.25 SD (HYPERAKTIV ASRS total 1.25 as upper end) |
| new_items | restless_rating_calib | {'combined': 1.301, 'inattentive': 1.071, 'men_no_adhd': 0.975} |  | Calibrated | multiplies the restless person shifts so the generated 1-5 answers reproduce the published gaps: combined +1.65 and inattentive-only +0.12 vs no ADHD (together ADHD 0.96, Adler 2019, and combined vs inattentive 1.53, Corominas-Roso 2015), men without ADHD 0.47 (Oerbeck 2019); set by scripts/step3d_calibrate_v1_6.py |
| new_items | overload_rating_calib | 1.114 |  | Calibrated | multiplies the overload ADHD shift so the generated answers reproduce SMD 1.17 (Jurek 2025); set by scripts/step3d_calibrate_v1_6.py |
| new_items | overload_day_share | 0.85 | [0.7, 0.9] | Assume | no day-to-day study found |
| new_items | overload_state_link | 0.4 | [0.2, 0.6] | Assume | no source found |
| new_items | overload_adhd_sd | 1.17 |  | Lit | sensory sensitivity SMD 1.17 (0.75-1.59), k = 13, adults and children (Jurek et al. 2025 JAACAP, doi 10.1016/j.jaac.2025.02.019) |
| new_links | noise_to_overload | 0.2 | [0.0, 0.5] | Assume | SD of overload per within-person SD of noise; no study found; upper bound from measured noise -> annoyance OR 1.20 per unit dB(A) (Zhang et al. 2020 Int J Health Geogr 19:50, Table 2; unit not stated) |
| new_links | response_state_link | 0.3 | [0.0, 0.5] | Assume | log reminder delay per SD of hidden state |
| app | reminder_median_min | 30.0 | [15.0, 60.0] | Assume | median delay to open the evening check-in without ADHD; no study found |
| app | reminder_adhd_mult | 1.64 |  | Lit | questionnaire notification response latency mean 19.14 vs 11.69 h (Sankesara et al. 2025 JMIR Form Res 9:e54531, Table 3) |
| app | reminder_log_sd | {'no_adhd': 0.68, 'adhd': 0.72} |  | Lit | lognormal sigma from CV = SD across notifications / mean: no ADHD 8.97/11.69 = 0.77, ADHD 15.88/19.14 = 0.83 (Sankesara 2025, Table 3); computed in scripts/step3a_paper_arithmetic.py |
| checkin_formats | shares | {'full': 0.7, 'coarse': 0.2, 'single': 0.1} |  | Ours + Design | full 1-5 items / coarse 3 levels (shown as 1, 3, 5) / single mood question; formats of our real datasets (OpenMHC single happiness item, coarse scales); shares Design |
| randomise | keys | ['population.medicated_share_adhd', 'population.responder_share_adhd', 'population.responder_share_no_adhd', 'population.watch_has_temp_share', 'adhd_effects.onset_shift_h', 'adhd_effects.comorbid_depression_state', 'adhd_effects.comorbid_anxiety_state', 'adhd_effects.pmdd_week_before_state', 'medication.rhr_bpm_on_dose', 'medication.state_relief_on_dose', 'medication.dose_changes_per_180d', 'cycle.temp_luteal_c', 'watch_layer.night_wear', 'checkin_layer.decline_per_week', 'checkin_layer.hard_self_answer_rate', 'checkin_layer.hard_self_flip', 'events.alcohol', 'events.intense_workout', 'sleep_adhd.latency_adhd_sd', 'sleep_adhd.wakeups_adhd_sd', 'new_signals.noise_icc', 'new_items.restless_state_link', 'new_items.restless_adhd_scale', 'new_items.overload_day_share', 'new_items.overload_state_link', 'new_links.noise_to_overload', 'new_links.response_state_link', 'app.reminder_median_min', 'medication.cycle_loss_in_window', 'support.evening_carryover'] |  | Design | v1.7 keys appended at the end so every v1.6 draw stays the same |
| cycle_symptoms | shares_file | reports/results/step3e_femstate_sorebreasts.json |  | Ours | fem-state shares none / mild / strong by window (period days 1-3, days 4-8, week before, other) and the within-person links, made by scripts/step3e_femstate_sorebreasts.py |
| cycle_symptoms | calib_file | reports/results/step3f_calibrate_v1_7.json |  | Calibrated | day-to-day persistence of each symptom's hidden level and their same-day link, set so the generated 0/1/2 answers reproduce the fem-state within-person r's; made by scripts/step3f_calibrate_v1_7.py |
| support | actions | ['breathing', 'mindfulness', 'music', 'movement', 'focus_sprint', 'quiet_break', 'morning_light'] |  | Design |  |
| support | suggest_rate | 0.5 |  | Design | share of days on which the app suggests one action, picked at random (micro-randomised design, so the app can learn what works for her); 0 switches the whole layer off |
| support | compliance | [0.53, 0.2] |  | Lit | mean and SD between people of the share of suggestions she follows: 2-min breathing exercises were done after 52.99% of 1,404 app prompts (Lachowicz et al. 2026, doi 10.1007/s10484-025-09760-8, p. 585); SD Assume |
| support | general_benefit | [0.2, 0.1] |  | Lit + Assume | momentary benefit of doing any guided action, SD units, mean and SD between people: coherent breathing was no better than the same exercise at a normal pace (Fincham et al. 2023b, doi 10.1038/s41598-023-49279-8), and stress fell after any prompted exercise (Schwerdtfeger 2025); size Assume, below the immediate drops reported (Lachowicz 2026: -0.44 on a 1-7 scale; Balban 2023) |
| support | specific_effect | {'breathing': 0.2, 'mindfulness': 0.2, 'music': 0.05, 'movement': 0.2, 'focus_sprint': 0.3, 'quiet_break': 0.0} |  | Lit + Assume | extra momentary benefit of the action itself, SD units, on top of the general benefit: breathing g = 0.35 over weeks (Fincham 2023); mindfulness similar within session (Balban 2023); music d = 0.22-0.29 in adults with ADHD but no specific gain over a general activity assumed (Zimmermann 2019); movement: vigor partial eta2 = .17 for about 45 min (Fritz 2016); focus sprint acts on the focus and task-start answers only (Biwer 2023: concentration d = 0.47, motivation d = 0.72; Smits 2025 and Goksu 2026 null or opposite); quiet break = decoy, no specific effect (no study; silence lowered mood in adults with ADHD, Zimmermann 2019) |
| support | specific_cv | 1.0 |  | Lit + Assume | person-specific effect = mean x (1 + cv x normal draw): spread as large as the mean, so some people get none or a small negative effect; I2 42-83% in the meta-analyses (Fincham 2023; Kim 2025), benefit depended on practice and on following the pacer (Lachowicz 2026) |
| support | evening_carryover | 0.2 | [0.0, 0.5] | Assume | share of the momentary effect left at the evening check-in: no effect at the next daily-life assessment and none on daily averages (Lachowicz 2026, p. 590: effects on anxiety 'do not persist over time'); 0.2 is an assumption, 0-0.5 in the randomised data |
| support | movement_steps | 2000 |  | Assume | a suggested 20-min walk adds about 2,000 steps (about 100 steps per minute; Assume) |
| support | light_onset_shift_h | -0.5 |  | Lit | morning bright light for 2 weeks advanced melatonin onset 31 min and mid-sleep 57 min in adults with ADHD (Fargason et al. 2017, doi 10.1016/j.jpsychires.2017.03.004); full shift after 10 uses in 14 days (they used it about 10 of 14 days), proportionally less with fewer uses |

---

## Appendix C. Evidence file: verbatim quotes

Each quote below is copied character for character from the paper's full text in PubMed Central (checked by script: every quote is an exact substring of the downloaded text). Section names are given; page numbers and screenshots of the PDF pages follow in step 7. Papers read only as abstracts are listed at the end with the quotes Consensus returned.

- **Fincham 2023** (Results) — DOI [10.1038/s41598-022-27247-y](https://doi.org/10.1038/s41598-022-27247-y) · full text https://pmc.ncbi.nlm.nih.gov/articles/PMC9828383/
  > "the random-effects meta-analysis (k = 12) displayed a small-medium but significant post-intervention between-group ES, g = − 0.35 [95% CI − 0.55, − 0.14]"
- **Fincham 2023** (Results) — DOI [10.1038/s41598-022-27247-y](https://doi.org/10.1038/s41598-022-27247-y) · full text https://pmc.ncbi.nlm.nih.gov/articles/PMC9828383/
  > "The average age was 41.7 (± 8.47) and 75% identified as female"
- **Fincham 2023** (Results) — DOI [10.1038/s41598-022-27247-y](https://doi.org/10.1038/s41598-022-27247-y) · full text https://pmc.ncbi.nlm.nih.gov/articles/PMC9828383/
  > "There was no significant correlation between estimated total duration of breathwork intervention/home practice and ES"
- **Balban 2023** (Results) — DOI [10.1016/j.xcrm.2022.100895](https://doi.org/10.1016/j.xcrm.2022.100895) · full text https://pmc.ncbi.nlm.nih.gov/articles/PMC9873947/
  > "breathwork participants completed 19.61 ± 7.73 of the 28 days"
- **Balban 2023** (Results) — DOI [10.1016/j.xcrm.2022.100895](https://doi.org/10.1016/j.xcrm.2022.100895) · full text https://pmc.ncbi.nlm.nih.gov/articles/PMC9873947/
  > "The average daily change per person in positive affect was 1.22 ± 2.34 for mindfulness meditation (p = 0.06) and 1.91 ± 3.38 for breathwork groups combined"
- **Balban 2023** (Results) — DOI [10.1016/j.xcrm.2022.100895](https://doi.org/10.1016/j.xcrm.2022.100895) · full text https://pmc.ncbi.nlm.nih.gov/articles/PMC9873947/
  > "The average daily change per person in state anxiety was −3.95 ± 4.16 for mindfulness meditation and −3.03 ± 3.83 for all breathwork groups combined"
- **Balban 2023** (Results) — DOI [10.1016/j.xcrm.2022.100895](https://doi.org/10.1016/j.xcrm.2022.100895) · full text https://pmc.ncbi.nlm.nih.gov/articles/PMC9873947/
  > "On average, mindfulness meditation participants completed 17.71 ± 9.25 of the 28 days"
- **Kim 2025** (Results) — DOI [10.1097/MD.0000000000044308](https://doi.org/10.1097/MD.0000000000044308) · full text https://pmc.ncbi.nlm.nih.gov/articles/PMC12440486/
  > "A random-effects meta-analysis revealed a statistically significant moderate effect in favor of the mindfulness group (SMD = 0.48, 95% CI [0.19, 0.76], P = .0009). Substantial heterogeneity was observed (I^2^ = 83%)"
- **Kim 2025** (Results) — DOI [10.1097/MD.0000000000044308](https://doi.org/10.1097/MD.0000000000044308) · full text https://pmc.ncbi.nlm.nih.gov/articles/PMC12440486/
  > "Although the overall effect size favored the mindfulness intervention (SMD = 0.31, 95% CI [−0.06, 0.67]), the difference was not statistically significant (P = .11)"
- **Kim 2025** (Discussion) — DOI [10.1097/MD.0000000000044308](https://doi.org/10.1097/MD.0000000000044308) · full text https://pmc.ncbi.nlm.nih.gov/articles/PMC12440486/
  > "Intervention durations ranged from 6 to 13 weeks"
- **Gosling 2025** (Discussion) — DOI [10.1136/bmj-2025-085875](https://doi.org/10.1136/bmj-2025-085875) · full text https://pmc.ncbi.nlm.nih.gov/articles/PMC12651917/
  > "acupuncture, cognitive behavioural therapy, mindfulness, and physical training showed large effect sizes on various outcomes, although the certainty of the evidence was systematically low or very low"
- **Fargason 2017** (Results) — DOI [10.1016/j.jpsychires.2017.03.004](https://doi.org/10.1016/j.jpsychires.2017.03.004) · full text https://pmc.ncbi.nlm.nih.gov/articles/PMC7959333/
  > "BLT advanced the phase of DLMO by 31 min"
- **Fargason 2017** (Results) — DOI [10.1016/j.jpsychires.2017.03.004](https://doi.org/10.1016/j.jpsychires.2017.03.004) · full text https://pmc.ncbi.nlm.nih.gov/articles/PMC7959333/
  > "Phase advances (in DLMO or mid-sleep time) were significantly correlated with decreased ADHD-RS total scores (r = −0.55 and r = −0.53"
- **Fargason 2017** (Discussion) — DOI [10.1016/j.jpsychires.2017.03.004](https://doi.org/10.1016/j.jpsychires.2017.03.004) · full text https://pmc.ncbi.nlm.nih.gov/articles/PMC7959333/
  > "Participants used the light box ~10 out 14 days on average"
- **Saville 2025** (Discussion) — DOI [10.3390/bs15010065](https://doi.org/10.3390/bs15010065) · full text https://pmc.ncbi.nlm.nih.gov/articles/PMC11762814/
  > "music listening studies, which only featured one involving adults"
- **Smits 2025** (Discussion) — DOI [10.3390/bs15070861](https://doi.org/10.3390/bs15070861) · full text https://pmc.ncbi.nlm.nih.gov/articles/PMC12292963/
  > "No significant difference in motivation, productivity, or fatigue was found between the break-taking techniques."
- **Smits 2025** (Results) — DOI [10.3390/bs15070861](https://doi.org/10.3390/bs15070861) · full text https://pmc.ncbi.nlm.nih.gov/articles/PMC12292963/
  > "87 (93%) women"
- **Fincham 2023b** (Results) — DOI [10.1038/s41598-023-49279-8](https://doi.org/10.1038/s41598-023-49279-8) · full text https://pmc.ncbi.nlm.nih.gov/articles/PMC10719279/
  > "the number of participants who self-reported practising 14 or more sessions (50% +) of the 28 days assigned was 160 (85%) for the intervention group and 167 (88%) for the p"
- **Zimmermann 2019** (Results) — DOI [10.3389/fpsyg.2019.01104](https://doi.org/10.3389/fpsyg.2019.01104) · full text https://pmc.ncbi.nlm.nih.gov/articles/PMC6529778/
  > "Both results show moderate effects of d = 0.22 for U_Sad_ and d = 0.29 for U_Hopeless._"
- **Zimmermann 2019** (Results) — DOI [10.3389/fpsyg.2019.01104](https://doi.org/10.3389/fpsyg.2019.01104) · full text https://pmc.ncbi.nlm.nih.gov/articles/PMC6529778/
  > "Specifically the total score for positive mood decreased significantly with U_Pos.Mood_ = -2.92, p = 0.004 (M_T0_ = 20.80; SD = 8.93 and M_T1_ = 17.30; SD = 9.96; d = 0.35)"

## Read in full from copies Ali provided (10 Dec)
Each quote is an exact substring of the copy (checked by script). Lachowicz 2026: Ali's PDF, saved as `docs/evidence/papers/Lachowicz2026_s10484-025-09760-8.pdf`. Biwer 2023: text Ali copied from the open-access web page (journal pages 353–367; the web text has no page numbers).
- **Lachowicz 2026** (p. 582 (PDF page 4), Methods) — DOI [10.1007/s10484-025-09760-8](https://doi.org/10.1007/s10484-025-09760-8)
  > "Participants were prompted through the mPath app to perform a 2-min SPB exercise"
- **Lachowicz 2026** (p. 585 (PDF page 7), Results) — DOI [10.1007/s10484-025-09760-8](https://doi.org/10.1007/s10484-025-09760-8)
  > "Participants in the experimental condition were prompted to engage in SPB as a JITAI a total of n = 1404 times, with a mean compliance rate of 52.99% (n = 744)."
- **Lachowicz 2026** (p. 585 (PDF page 7), Results) — DOI [10.1007/s10484-025-09760-8](https://doi.org/10.1007/s10484-025-09760-8)
  > "Macro-level daily-life analyses revealed no effect of SPB on average state levels of state anxiety, state PC, and RMSSD in IP."
- **Lachowicz 2026** (p. 590 (PDF page 12), Discussion) — DOI [10.1007/s10484-025-09760-8](https://doi.org/10.1007/s10484-025-09760-8)
  > "although the fact that we don’t find effects on next-moment ESM assessments suggest that, at least for anxiety, they do not persist over time."
- **Lachowicz 2026** (p. 586 (PDF page 8), Table 1) — DOI [10.1007/s10484-025-09760-8](https://doi.org/10.1007/s10484-025-09760-8)
  > "Sex (female) 31 (77.50%) 33 (82.50%)"
- **Biwer 2023** (Methods, Participants) — DOI [10.1111/bjep.12593](https://doi.org/10.1111/bjep.12593) · https://onlinelibrary.wiley.com/doi/10.1111/bjep.12593
  > "These students studied at a medium-sized university in the Netherlands with a mean age of 21.4 years (SD = 2.7), 85% female."
- **Biwer 2023** (Results, Task experiences) — DOI [10.1111/bjep.12593](https://doi.org/10.1111/bjep.12593) · https://onlinelibrary.wiley.com/doi/10.1111/bjep.12593
  > "Participants in the self-regulated break condition were significantly more fatigued, t(238.33) = −2.20, p = .029, d = −.46, more distracted, t(240.67) = −3.45, p < .001, d = −.71, less concentrated, t(249.47) = 2.35, p = .020, d = .47 and less motivated to start studying again, t(587) = 3.81, p < .001, d = .72, compared to both systematic conditions."
- **Biwer 2023** (Results, Task completion) — DOI [10.1111/bjep.12593](https://doi.org/10.1111/bjep.12593) · https://onlinelibrary.wiley.com/doi/10.1111/bjep.12593
  > "At the end of the study session, there was no difference in overall task completion between the conditions, F(2, 86) = 1.85, p = .164."

## Read through the author's thesis (not the journal text)
- **Fritz 2016** — DOI [10.1249/MSS.0000000000000864](https://doi.org/10.1249/MSS.0000000000000864) · thesis https://openscholar.uga.edu/record/7813/files/fritz_kathryn_m_201508_ms.pdf (p. 36, as reported by the fetch tool; check in the PDF)
  > "The improvements in mood were transient, lasting approximately 45 minutes."

## Abstract-level only (quotes as returned by Consensus; full text not read)
See `docs/consensus/Consensus_support_actions_2026-12-09.md` for the quotes with their section labels: Fincham 2023b (placebo RCT, also read in full above), Shao 2024, Pilcher 2025, Riedl 2026, Bentley 2023, Kenter 2023 (Lachowicz 2026 now read in full, above).

Quotes in this file: 18 PMC quotes + 8 quotes from Ali's copies (all checked by script) + 2 Zimmermann + 1 Fritz.

## Added 10 Dec 2026 (all support candidates; PubMed Central full text via the PubMed connector, copied from the downloaded text)

- **Nigg 2024** (Results) — DOI [10.1016/j.jaac.2023.12.014](https://doi.org/10.1016/j.jaac.2023.12.014) · full text https://pmc.ncbi.nlm.nih.gov/articles/PMC11283987/
  > "It yielded a statistically significant non-zero overall effect (g=0.249; 95% CI=0.135,0.363; p<0.0001)."
- **Nigg 2024** (Results, non-ADHD participants) — same DOI
  > "The random-effects meta-analysis (k=11, N=335) yielded a statistically significant negative effect of white/pink noise on task performance (g=−0.206; SE=0.063; 95% CI: −0.330, −0.081; p=0.001)"
- **Jo 2018** (Results) — DOI [10.1038/s41598-018-34303-z](https://doi.org/10.1038/s41598-018-34303-z) · full text https://pmc.ncbi.nlm.nih.gov/articles/PMC6214933/
  > "The meta-analysis of two studies[13],[18] showed that the heat patch had a more favorable effect on the severity of menstrual pain compared with analgesic medication (n = 274; SMD −0.72; 95% confidence interval [CI] −0.97 to −0.48; P < 0.001)"
- **Armour 2019** (Results, heat) — DOI [10.1186/s12906-019-2433-8](https://doi.org/10.1186/s12906-019-2433-8) · full text https://pmc.ncbi.nlm.nih.gov/articles/PMC6337810/
  > "The pooled effect of heat therapy (Fig. 4) showed a moderate reduction in menstrual pain (N = 4, n = 639 g = 0.73, 95% CI 0.06 to 1.40, I^2^ = 92.9,)."
- **Armour 2019** (Results, exercise) — same DOI
  > "The overall pooled effect of exercise (Fig. 4) showed a large reduction in overall menstrual pain (N = 5, n = 575, g = 2.2, 95% CI 0.97 to 3.35, I^2^ = 96.7)."
- **Pearce 2020** (Results) — DOI [10.3399/bjgpopen20X101032](https://doi.org/10.3399/bjgpopen20X101032) · full text https://pmc.ncbi.nlm.nih.gov/articles/PMC7465566/
  > "The meta-analysis showed a statistically significant reduction in SMD for psychological symptoms in the exercise group relative to comparators (SMD = -1.67; 95% CI = −2.38 to –0.96)."
- **Kragh 2025** (Conclusion) — DOI [10.1111/jsr.70088](https://doi.org/10.1111/jsr.70088) · full text https://pmc.ncbi.nlm.nih.gov/articles/PMC12856134/
  > "The transdiagnostic sleep intervention was effective in out‐patients with sleep problems comorbid with depression, attention deficit disorder, or bipolar disorder."
- **Carvalho 2023** (Results) — DOI [10.1192/j.eurpsy.2023.2422](https://doi.org/10.1192/j.eurpsy.2023.2422) · full text https://pmc.ncbi.nlm.nih.gov/articles/PMC10377453/
  > "All groups had a mean MPR above 100%, and there was no statistically significant difference between groups (KW = 1.00, p = 0.606, ES = 0.0176) (see Figure 3)."
