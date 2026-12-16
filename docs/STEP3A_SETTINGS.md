# Step 3a: new settings for synthetic v1.6 (draft for review, 8 Dec 2026)

v1.5 stays frozen. This table lists only what v1.6 adds or changes.

**Source tags (same as v1.5):**
- **Lit** = a published number. Extracted by reading the paper; numbers marked † are re-checked against the paper's table before freezing.
- **Ours** = our real-data aggregates (`reports/results/step3a_aggregates.json`, `step1c_correlation_map.csv`).
- **Design** = our choice.
- **Assume** = no source; varied across the range in brackets.

## A. People

| Setting | Value [range] | Tag | Source |
|---|---|---|---|
| People | 2,000 women (as v1.5) + 1,000 men (500 with ADHD, 500 without) ✅ decided | Design | Keeps the women comparable with v1.5; if results for men are poor, drop them and say "women only" |
| ADHD share, men | 0.50 (balanced) | Design | Realistic reference: persistent adult ADHD men 4.99% vs women 4.49%, difference not significant (Song et al. 2021, J Glob Health 11:04009, Table 1) |
| Cycle status, women | Natural / hormonal contraception (shares as v1.5) | Lit (v1.5) | Unchanged |
| After menopause | Not added (age range 18–45 unchanged) ✅ decided: future extension | Design | Needs menopause effects (hot flushes, sleep, age) not yet researched |
| Men: cycle, PMDD | None | Design | — |
| Resting heart rate, men vs women | Men about 2 bpm lower | Ours + Lit | OpenMHC 60.4 vs 62.3; LifeSnaps 65.1 vs 66.9; women higher in all age brackets, no bpm difference stated (Quer et al. 2020, PLoS ONE 15(2):e0227709, PMC7001906) ✓ |
| HRV, men vs women | Men higher (RMSSD +25%, SDNN +8%) | Ours | LifeSnaps RMSSD 44.4 vs 35.4; OpenMHC SDNN 34.8 vs 32.1 |
| Sleep length, men vs women | Men about 13 min shorter | Ours | OpenMHC 497 vs 511 min; LifeSnaps 387 vs 400 |
| Steps, men vs women | No difference | Ours | LifeSnaps 8,579 vs 8,783; OpenMHC 6,717 vs 6,589 |
| ADHD inattention, men vs women | Men +0.17 SD | Lit | Adult rating scales, female − male SMD −0.17 (−0.28 to −0.07); hyperactivity no difference (Young et al. 2024, Psychol Med 54(14):3763-3784, PMC11578919, Table 1 + text: "women scored significantly lower than men in the domain of inattention") ✓ |

## B. Two new check-in items (1–5)

| Setting | Value [range] | Tag | Source |
|---|---|---|---|
| Restless/impulsive: share of variance day to day | 0.90 (ICC 0.10) | Lit | Roberts, Eisenlohr-Moul, Martel 2018, Psychoneuroendocrinology 88:105-114, PMC5803442 (32 young women, not an ADHD sample) ✓ |
| Restless/impulsive: ADHD level shift (average over ADHD) | 0.96 SD [0.8, 1.25] | Lit ✓ (our arithmetic) | US ASRS norms, 465 self-reported ADHD vs 21,932 without: 8 hyperactivity/impulsivity item means, d = 0.89–1.16, median 0.96 (Adler et al. 2019, Int J Clin Pract 73:e13260, PMC6585602, Table 3; d computed by us with the no-ADHD SD). Cross-check: HYPERAKTIV ASRS total SMD 1.25 (Ours, clinic controls) |
| Restless/impulsive: combined vs inattentive-only type | Combined +1.65 SD, inattentive-only +0.12 SD (average 0.96 with v1.5's 45% inattentive share) | Lit ✓ (our arithmetic) | Adult ADHD, CAARS hyperactivity 22.27 (6.39) combined vs 12.58 (6.25) inattentive = 1.53 SD gap (Corominas-Roso et al. 2015, Int J Neuropsychopharmacol 18(9):pyv027, PMC4576517, Table 2; 58 combined, 38 inattentive). Not the ASRS; same direction in HYPERAKTIV (ASRS total 50.3 vs 44.3) |
| Restless/impulsive: men vs women | Men without ADHD +0.47 SD above women without ADHD; men with ADHD same as women with ADHD ✅ decided | Lit ✓ | General population: ASRS-6 hyperactivity/impulsivity men 2.97 (1.69) vs women 2.19 (1.63), d = 0.47, about 75,000 Norwegian parents (Oerbeck et al. 2019, J Atten Disord 23(1):3-11, online 2015, PMC6291909, Table 2); within ADHD no sex difference in hyperactivity (Young et al. 2024) |
| Restless/impulsive: link to the hidden daily state | 0.5 [0.3, 0.7] | Assume | No source found |
| Restless/impulsive: cycle effect | None | Lit | No phase effect for hyperactivity (Roberts 2018) |
| Sensory overload (noise, crowds, light, touch; "How much did noise, crowds, light or touch overwhelm you today?"): ADHD level shift | +1.17 SD | Lit | Sensory sensitivity SMD 1.17 (0.75–1.59), present in adults and children (Jurek et al. 2025, JAACAP, doi 10.1016/j.jaac.2025.02.019; k = 13) ✓ |
| Sensory overload: share of variance day to day | 0.85 [0.7, 0.9], same with and without ADHD | Assume | No day-to-day study found; no guessed ADHD extra (decided) |
| Sensory overload: link to the hidden daily state | 0.4 [0.2, 0.6] | Assume | — |

## C. Sleep

| Setting | Value [range] | Tag | Source |
|---|---|---|---|
| ADHD night-to-night spread: duration | × 1.34 | Lit | SD 1.55 h vs 1.16 h (Denyer et al. 2025, BMC Psychiatry 25:294, PMC11951673, Table 4) ✓ |
| ADHD night-to-night spread: onset | × 1.19 | Lit | 2.03 h vs 1.71 h (same) |
| ADHD night-to-night spread: efficiency | × 1.15 | Lit | 4.23% vs 3.67% (same) |
| **ADHD mean sleep onset (v1.5: +1.0 h)** | **0.5 h [0, 1.0]** ✅ decided | Lit (conflict) | Body-clock studies show a later melatonin onset (Van Veen 2010); the wearable study shows no mean difference (onset 00:25 vs 00:23, p = 0.68, Denyer 2025, Table 3) ✓ |
| Time to fall asleep, without ADHD | 17 min (SD 26) | Lit | Apple Watch value (PSG 15, SD 23) in 29 healthy adults (Robbins et al. 2024, Sensors 24(20):6532, PMC11511193, Table 4) ✓ |
| Time to fall asleep, ADHD | + 0.8 SD (0.8 × 26 = about +21 min; corrected 9 Dec, was "+16") | Lit | Actigraphy Hedges g 0.80 (0.46–1.14), k = 4 (Díaz-Román, Mitchell, Cortese 2018, Neurosci Biobehav Rev 89:61-71, Table 3; Hedges-corrected SMD) ✓ |
| Wake-ups per night, without ADHD | 1.9 (SD 2.3) | Lit | Verily Study Watch value (PSG 2.17, SD 1.96), healthy adults (Saeb et al. 2024, Front Sleep 3:1481878, PMC12713921, Table 3) ✓ |
| Wake-ups, ADHD effect | 0 [0, +0.5 SD] | Lit / Assume | Objective awakenings not different (PSG, Garbazza 2018); self-reported more (SMD 0.56, Díaz-Román 2018, Table 2) ✓ |

## D. Other watch signals

| Setting | Value (women / men) | Tag | Source |
|---|---|---|---|
| Respiratory rate (breaths/min): mean · between SD · within SD · day-to-day persistence | 16.7 · 2.6 · 1.8 · 0.22 / 16.2 · 2.7 · 1.5 · 0.26 | Ours | OpenMHC (133 / 390 people) |
| Respiratory rate during illness | + 0.7 of her own SD, days −1 to +5 | Lit | Symptomatic COVID-19, nocturnal respiratory rate, per-person Cohen's d, mean +0.70 (SD 1.2), window D−1 to D+5, Fitbit devices (Natarajan et al. 2021, npj Digit Med 4:136, PMC8443549) ✓ |
| Walking heart rate (bpm) | 102.2 · 12.4 · 11.2 · 0.16 / 96.8 · 11.5 · 10.8 · 0.16 | Ours | OpenMHC (289 / 822 people); within-person correlation with resting heart rate 0.25 |
| Stand time (hours/day as released) | 1.54 · 0.64 · 0.77 · 0.24 / 1.91 · 0.72 · 0.89 · 0.25 | Ours | OpenMHC (284 / 811 people) |
| Time in daylight | ✅ decided: future extension (not in v1.6) | — | No usable effect size; level would be 1.7 h/day (Didikoglu et al. 2023, PNAS, light loggers) |
| Noise exposure (dBA, daily 8-h average): mean | 71.9 dBA | Lit | Apple Hearing Study, Univ. Michigan, study update 28 Oct 2020 (https://sph.umich.edu/applehearingstudy/study-updates/70-million-hours.html); 25% of participants above the WHO limit on average (Apple Newsroom, Mar 2021) |
| Noise exposure: between-person SD | 6 dB | Lit ✓ | Body-worn dosimeters, 34 people: random-intercept SD 6 dB (Jorgensen, Tufts, Skoe 2025, J Acoust Soc Am 157(2):1483, PMC11878219) |
| Noise exposure: fixed person share (ICC) | 0.25–0.5, varied | Lit ✓ | Jorgensen 2025: ICC 0.25 for daily means; Flamme et al. 2012 (Int J Audiol, 286 people, PMC4685462): r ≈ 0.51 between visits |
| Noise exposure: men vs women | No difference | Design | Only an occupational sample (Flamme 2012, dosimeter runs: men about 1.5 dB louder at the 70th percentile, about 3 dB at the 95th) ✓; not general population |
| Louder day → more sensory overload | Small positive link [0, upper bound], also run at 0 | Assume | No study found; closest: measured momentary noise → annoyance OR 1.20 per dB (Zhang et al. 2020, Int J Health Geogr 19:50, PMC7685569), used only as an upper bound; the paper does not state the unit (sound level is not in its list of standardised variables, so probably per 1 dB) — unconfirmed |
| Noise / overload extra day-to-day spread in ADHD | None | Design | Not found in any study; no guessed ADHD extras (decided) |

## E. App response time

| Setting | Value | Tag | Source |
|---|---|---|---|
| Delay to open the evening check-in, without ADHD | Median 30 min | Assume | No study for an evening reminder |
| ADHD: delay | × 1.64 | Lit | Mean delay 19.1 h vs 11.7 h to questionnaire notifications (Sankesara et al. 2025, JMIR Form Res 9:e54531, PMC11798566, Table 3; 19.14 vs 11.69 h) ✓ |
| ADHD: within-person spread of delay | × 1.77 | Lit | SD of her delays across notifications 15.88 h vs 8.97 h (same table) ✓ |
| Link to the hidden daily state | 0.3 [0, 0.5] | Assume | — |

## F. More variety (fixes the synthetic → OpenMHC transfer failure)

| Setting | Value | Tag |
|---|---|---|
| Each person's key settings drawn across their ranges (cycle effect, noise, check-in rate, wear rate) | Ranges from v1.5 `settings.yaml` ✅ decided | Design (domain randomisation, Tobin et al. 2017) |
| Check-in formats: full 1–5 / coarse 3-level / single item | 70% / 20% / 10% | Ours (formats of our real datasets) + Design |
| Patchy check-in periods | Engagement decay range widened to the real 59–75% check-in rate | Ours |

## Decisions (Ali, 8 Dec 2026)

1. ADHD sleep onset: 0.5 h later, range 0–1.0 h.
2. Men: 1,000 (500 with ADHD, 500 without).
3. After menopause: future extension.
4. Daylight: future extension.
5. Sensory overload: own check-in item; ADHD differences only where a paper gives the number.
6. Noise exposure from the Apple Watch: added, generated from papers; any guessed link is also run at 0.
7. Restless/impulsive: ADHD +0.96 SD (combined +1.65, inattentive-only +0.12) from papers (option B); men without ADHD +0.47 SD, men with ADHD same as women with ADHD.

## Re-check result (9 Dec 2026)

A helper re-opened all 19 paper values (summarising fetch, one route each). 16 match; ✓ marks them. Corrections made: Apple Watch latency paper is Robbins et al. 2024 (3 devices; 17 min is the Apple Watch value); wake-ups 1.9 is the Verily watch value; Díaz-Román 2018 is in Neurosci Biobehav Rev, not Sleep Med Rev; Oerbeck print year 2019; Denyer mean onset is in Table 3.

**Hand-check list:** checked on 9 Dec against the paper text: Natarajan ✓ (respiratory rate, Cohen's d, Fitbit); Young ✓ (women lower than men on inattention); Flamme ✓ (runs; 70th / 95th percentile). Zhang: unit not stated in the paper — stays unconfirmed; used only as an upper bound for a guessed link.

## Domain randomisation in v1.6 (Ali, 9 Dec 2026)

- **What:** each synthetic person gets her own settings, drawn across the sourced ranges in `settings.yaml` (cycle effect, noise, check-in rate and format, wear rate, ADHD effects), instead of everyone sharing one fixed set. The generator code and the ranges are frozen as v1.6; v1.5 stays untouched.
- **Why:** synthetic-only models did not beat the simple rule on real data (worse on OpenMHC and fem-state; gap review, Dec 2026). Domain randomisation is the standard sim-to-real fix: "With enough variability in the simulator, the real world may appear to the model as just another variation" (Tobin et al. 2017, IROS, arXiv:1703.06907, abstract).
- **Freezing still holds:** the code and ranges are frozen to protect the benchmark (bug review, Dec 2026); the variety comes from the draws, not from later edits.
- **Test (step 4):** train on v1.6 fixed settings vs v1.6 randomised settings; test both on the 6 real datasets (train-synthetic-test-real vs train-real-test-real table, plus a real-vs-synthetic classifier). Randomisation is kept only if it helps on real data.

## Evidence rule for the presentation (Ali, 9 Dec 2026)

Every number we use from a paper must have an exact proof for the presentation: the verbatim sentence or table row, table/page number, full citation and link. Collected in one evidence file (to build; screenshots of the table where possible).

## 3b code (9 Dec 2026)

`bw/synth/generator_v1_6.py` + `bw/synth/settings_v1_6.yaml` (v1.5 files unchanged; hashes still match FROZEN.json). Smoke test added to `tests/run_all.py` (5/5 PASS on the laptop). Choices made in the code, for Ali to see:
- New items use 1–5 where 5 = very much (more symptom); the old items keep their direction.
- Coarse check-in format = 3 levels shown as 1 / 3 / 5; single format = only the mood question (logs such as bleeding and medication stay).
- The hard-day label uses the same 5 items as v1.5 (new items not added to it), so targets stay comparable.
- Noise days are independent (no day-to-day persistence found).
- Stand time is in the units of the OpenMHC daily release (values about 1–2, read as hours), column `stand_time`.
- Men's depression and anxiety shares are copied from the women's: **Assume, to source** before freezing.
- New seed for v1.6: 20261209.

## Still open before 3b

- Re-check the † numbers against the paper tables (incl. the noise values: the helper read summaries, not page text).
- Ali's generator reminder: resolved (domain randomisation, see above).
