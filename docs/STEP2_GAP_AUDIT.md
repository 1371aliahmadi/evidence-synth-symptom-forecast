# Step 2: gap audit (8 Dec 2026)

**What this is:** for each symptom area and question, what already exists and what is missing.
- Checked against the files: generator settings, `truth.parquet`, scripts, `reports/results`, the iOS build doc, `bw/fhir_export.py`.
- "Reuse" = exists and tested; don't rebuild.
- Step numbers: 3 synthetic v1.6 · 4 model comparison · 5 phone export · 6 support + iOS spec.

## By symptom area

| # | Area | Synthetic v1.5 | Real data | Method / result | iOS doc | Gap → step |
|---|---|---|---|---|---|---|
| 1 | Attention | Focus and starting-task items; SART tap test values (not used by any model) | IFH "attentive" | Part of Q1 forecast | Both check-in items | App response time: not modelled → 3 (setting from Sankesara 2025), 6 |
| 2 | Restlessness / impulsivity | **None** | **None** | None | None | New item → 3 (settings from papers; no real data), 6 |
| 3 | Emotions and stress | Mood, calm, overwhelm; comorbidity raises mood noise | All 6 datasets | Q1; 1c: no watch link | Items + "what came with harder days" | **Reuse** |
| 4 | Sleep and body clock | Length, onset (ADHD +1 h), efficiency (ADHD shift) | 6 datasets; 1c done | Used in Q1 | Sleep in HealthKit + "today vs usual" | ADHD sleep **variability** not modelled (Denyer 2025); time to fall asleep, wake-ups, daylight missing → 3; sleep-regularity card + report chart → 6 |
| 5 | Energy and fatigue | Energy item; steps, active minutes | PMData, LifeSnaps, fem-state | 1c: sleep → fatigue | Item | **Reuse** |
| 6 | Cycle | Cycle, windows, responders, PMDD, wrist temperature | fem-state | Q2 pattern test (exhaustive, golden file), Q4 PMDD, C-PASS rule (`bw/flags.py`) | Pattern test spec; PMDD not ported | C-PASS port + golden file → 5; pattern repeat on fem-state (real check) → 4 |
| 7 | Medication | Class, adherence, dose changes (truth) | None | Heart rate after dose change (NICE flag in `bw/flags.py`) | Item + adherence in report | Adherence by cycle window in the report → 6 |
| 8 | Sensory overload | **None** | **None** | None | None | New item → 3 (prevalence from Jurek 2025; day-to-day effect assumed), 6 |
| 9 | Illness | Illness truth, heart rate / temperature / HRV effects | None real | Q3 MLP 0.70 (synthetic only); iOS doc uses an untested rule | Rule (marked experimental) | Respiratory rate missing → 3; phone-ready illness model vs rule → 4, 5 |
| 10 | Harder-day context | Pain, caffeine; truth has stress, travel, alcohol, workouts | — | `context_links` in `bw/engine.py` | Spec exists | Port + golden file → 5 |
| — | Other watch signals | Walking heart rate, stand time, respiratory rate missing | OpenMHC has them | 1c: no symptom link | Not read | Add for realism only (illness, energy) → 3; read in iOS → 6 |

## By question

| Question | Exists | Missing → step |
|---|---|---|
| 1. Next 1–3 days | Tomorrow: synthetic GRU + real-data logistic (phone JSON + golden file). **Labels 2–3 days ahead can be cut from the v1.5 truth already** (no new generator needed). Real 3–7 day trend test from v1.4 (phase 4e) | 2- and 3-day models on synthetic + real, current pipeline → 4 |
| 2. Right now | "Today vs usual" + cycle-adjusted usual (spec in iOS doc) | Illness approach for the phone → 4, 5 |
| 3. Cycle pattern | Done; exhaustive version + golden file | Real repeat test (fem-state) → 4 |
| 4. Support | Randomised design (50% none), 2–4 h rating (iOS doc) | Which actions (music etc.) → 6; support effects in synthetic data only if needed to test the analysis → 3 (optional) |
| 5. Feedback | iOS doc (corrections, "was today hard?", disagree button) | **Reuse** |
| 6. Doctor report | iOS doc section | New areas (restless, sensory, sleep regularity, response time, adherence by cycle) → 6 |
| 7. Research (FHIR) | `bw/fhir_export.py`, schema-checked; consent and de-identification in iOS doc | Codes for the new items; official HL7 validator; forecasts from the real-data model → 5 |
| B1 PMDD hint | C-PASS (Python), synthetic Q4 | Port → 5 |
| B2 Medication × cycle | Data in synthetic | Report section → 6 |
| B3 Harder-day context | `context_links` | Port → 5 |

## Not on the symptom map but built before (decide: keep or drop)

| Item | Where |
|---|---|
| Health-check flags: irregular cycles (FIGO), heart rate after a dose change (NICE), home blood pressure, sleep (AASM), PHQ-8 / GAD-7, OpenMHC sleep-disorder and blood-pressure models | `bw/flags.py`, doctor PDF |
| ADHD screening estimate (ASRS / WURS model, HYPERAKTIV) | `phase15b`; app shows totals only |
| SART tap test | Synthetic values; Streamlit component |

## Avoided repeat work
- Labels 2–3 days ahead come from the existing truth.
- The cycle pattern test, C-PASS, `context_links`, the FHIR exporter, the phone Q1 model and the iOS doc sections 1–12 are reused.
- Emotions, stress and energy need no new data.
- v1.6 only adds what is listed above.
