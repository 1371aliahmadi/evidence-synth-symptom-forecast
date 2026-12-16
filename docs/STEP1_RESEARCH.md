# Step 1 research: signals, datasets, papers (8 Dec 2026)

Input for the symptom map (step 1d). Every item was checked on its own page unless marked **unverified**. Items marked **summary** were read only in a news or secondary summary; check the original paper before citing them in the report.

## 1a. Apple Watch / HealthKit signals

| Signal | HealthKit type | Device and recording | In OpenMHC? | Decision |
|---|---|---|---|---|
| Time in daylight | `timeInDaylight` (iOS 17 / watchOS 10) | Ambient light sensor, automatic; SE 2nd gen, Series 6+ and Ultra (Apple community answer) | No | Keep. Effect assumed; no dataset has it |
| Sleep stages | `sleepAnalysis`: `asleepCore`, `asleepDeep`, `asleepREM`, `awake`, `inBed` | Apple Watch, automatic | No (asleep / in bed only) | Keep, as derived values: time to fall asleep, wake-ups, efficiency, regularity |
| Noise exposure | `environmentalAudioExposure` | Noise app, periodic, no recording of sound | No | Optional; stronger for the autism extension |
| State of Mind | `HKStateOfMind` (iOS 18 / watchOS 11) | Logged by her in the Mindfulness app, not automatic | No | Optional import only |
| Breathing disturbances | `appleSleepingBreathingDisturbances` (iOS 18 / watchOS 11) | SE 3, Series 9–11, Ultra 2–3 | No | Health-check flag only |
| Wrist temperature | `appleSleepingWristTemperature` | SE 3, Series 8–11, Ultra 1–3 | No | Already used (missing on older watches) |
| Respiratory rate | `respiratoryRate` | Automatic, during sleep | Yes (730 people) | Keep |
| Walking heart rate, stand time, heart rate | `walkingHeartRateAverage`, `appleStandTime`, `heartRate` | Automatic | Yes | Keep |
| Blood oxygen | `oxygenSaturation` | Not available on some US watches since Jan 2024 | No | Drop |

**OpenMHC contents** (counted locally):
- 19 minute channels: phone steps, distance and stairs; watch steps, distance, heart rate and active energy; asleep / in bed; 10 workout types.
- 7 watch daily series:

| Series | People |
|---|---|
| Resting heart rate | 1,340 |
| HRV | 1,298 |
| Walking heart rate | 1,277 |
| Stand time | 1,263 |
| VO2max | 1,100 |
| Respiratory rate | 730 |
| Basal energy | 2,815 |

- Happiness: 1,745 people, 25,527 person-days (27,428 entries; some days have more than one); `scripts/repro_openmhc_counts.py`.
- No wrist temperature, sleep stages, noise, daylight or period log.

## 1b. Datasets (free download or free sign-up only)

| Dataset | Access (checked) | Content | Use |
|---|---|---|---|
| Loneliness and well-being in Finnish immigrants — https://datadryad.org/dataset/doi:10.5061/dryad.qz612jmrn | Direct download; Dryad applies CC0 to all datasets (Dryad terms) | 39 adults, 28 days; Samsung watch, Oura ring, phone; daily 0–10 emotions and loneliness; weekly PHQ-9; zip 1.97 GB | Add to the correlation map (1c) |
| Wearable HRV + sleep diaries (Sci Data 2025, DOI 10.1038/s41597-025-05801-3; figshare 10.6084/m9.figshare.28509740) | CC BY 4.0 per the paper; **figshare page unverified** | 49 adults (25 women), 4 weeks, Samsung watch, daily sleep diary | Add to 1c once Ali has opened the page |
| IFH Affect (have it) = "UC Irvine students 2020" (Zenodo 10458511 / Dryad) | CC0 | Also contains phone ambient light | Daylight stand-in |
| MindGame — https://zenodo.org/records/16113319 | Open, CC BY 4.0 | 5 ADHD + 7 controls, 1 week, Galaxy Watch 4; no ratings | ADHD vs control signal check only |
| Light exposure — https://zenodo.org/records/20549030, https://zenodo.org/records/16895189 | Open, CC BY 4.0 | Light loggers, 191 adults; no symptoms | Realistic daylight values for synthetic data |
| BIDSleep (PhysioNet, open access) | Open access (not credentialed) | Apple Watch heart rate + motion, EEG sleep stages, 47 adults | Sleep-stage realism (optional) |
| Nurses stress (Dryad) | Only part downloadable | 15 women, 1 week, daily stress | Optional |
| StudentLife | Download link, no terms shown (not followed) | Phone sensing + daily self-reports, no watch | Optional |

**Not usable under the free/sign-up rule:**
- **mcPHASES, GLOBEM:** PhysioNet credentialed.
- **Tesserae:** data use agreement.
- **ETRI Lifelog:** licence form, unclear.
- **KIT Apple Watch + mood study:** email the authors.
- **Oura and Fitbit cycle studies:** on request.
- **ADHD fidgeting and mind-wandering studies, ART/RADAR-base:** no public data.

**Gap:** no open dataset combines ADHD + cycle + Apple Watch + daily ratings.

## 1b. Papers

| Topic | Finding | Population | Measurable by | Strength | Source |
|---|---|---|---|---|---|
| Day-to-day variation | Daily symptom variance mostly within the person: about 85% (inattention), about 90% (hyperactivity) | 32 young women, not diagnosed | Check-in | Weak–moderate | Roberts, Eisenlohr-Moul, Martel 2018, Psychoneuroendocrinology — https://pmc.ncbi.nlm.nih.gov/articles/PMC5803442/ |
| Cycle | Inattention higher after ovulation; low estradiol + higher progesterone predicts next-day symptoms | same | Cycle log + check-in | Weak–moderate | Roberts 2018 |
| Cycle, women on stimulants | Worst during the period, mildest mid-follicular; mostly not significant after correction | 30 women | Cycle log + check-in | Weak — **original not found** (checked 8 Dec): only news reports (PsyPost, Mar and Oct 2026); don't cite numbers | Zaritsky, Reed, Evans, J Atten Disord |
| Cycle, women with ADHD (daily) | Symptoms and executive function worse in more impulsive women; cycle effects clearer in women with lower impulsivity | Women with ADHD, daily monitoring | Cycle log + check-in | Weak–moderate (abstract only) | Martel, Goh, Eng, Nirjar — "Impulsivity Moderates End-of-Cycle but not Midcycle Effects on Executive Function and ADHD Symptoms" |
| ADHD and PMDD | Women with an ADHD diagnosis, or high ASRS scores, more likely to have provisional PMDD (PSST) | Self-reported diagnosis, large online sample | PMDD hint in the doctor report | Moderate (numbers not yet read) | Br J Psychiatry 2025;226(6):410–417 — https://pubmed.ncbi.nlm.nih.gov/40528384/ |
| Cycle and cognition, review | Cognitive functioning fluctuates with the cycle; impairments clearest in women with ADHD and/or mood disorders | Review | Check-in | Weak–moderate (narrative review) | Wynchank, Sutrisno, van Andel, Kooij — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12786913/ |
| Premenstrual dose increase | 30–50% higher dose around the period; all 9 improved; no control group | 9 women | Doctor report | Weak (case series) | de Jong et al. 2023, Front Psychiatry — https://pmc.ncbi.nlm.nih.gov/articles/PMC10751335/ |
| Hormones, review | Limited evidence; menstrual irregularity OR 3.40 for persistent ADHD | 11 studies | Cycle log | Moderate review of weak studies | Osianlis et al. 2025 — https://pmc.ncbi.nlm.nih.gov/articles/PMC12145478/ |
| Perimenopause (future extension) | Severe symptoms 54.2% vs 30.1% (PR 1.80) | 535 vs 4,857 women | Check-in | Moderate | Smári et al. 2025, Eur Psychiatry — https://pmc.ncbi.nlm.nih.gov/articles/PMC12538516/ |
| Sex differences | Small differences only | 52 studies | — | Strong | Young et al. 2024, Psychol Med — https://pmc.ncbi.nlm.nih.gov/articles/PMC11578919/ |
| Emotional dysregulation | Roughly 34–70% of adults (secondary figure); 55% extreme vs 95% of controls | Adults | Check-in only | Moderate | Bogdańska-Chomczyk 2025; Surman 2013 |
| Sleep regularity | Mean sleep similar; night-to-night SD of duration 1:33 vs 1:10 h; more variable onset, offset, efficiency | 20 ADHD vs 20, 10 weeks, Fitbit | **Watch** | Moderate | Denyer et al. 2025, BMC Psychiatry — https://pubmed.ncbi.nlm.nih.gov/40148870/ |
| Body clock | Delayed sleep phase in 73–78%; later chronotype | Adults and children | Watch sleep timing | Strong | Bijlenga 2019; Coogan & McGowan 2017; Van Veen 2010 |
| Falling asleep | Latency 21.3 vs 10.8 min; limb movements not different | 15 vs 18 adults | Watch sleep onset | Weak | Garbazza et al. 2018, Front Psychiatry |
| Restlessness | Activity higher in children; no adult evidence | 24 studies, children | Watch steps (extrapolation) | Strong in children only | Sleep Med Rev 2016 — https://pubmed.ncbi.nlm.nih.gov/26163053/ |
| Activity → impulsivity | More activity → more impulsivity in the next interval (ADHD β = −.09) | 36 ADHD, 137 controls, 3-day EMA | Watch activity | Weak | Ruf et al. 2023, JMIR Ment Health — https://mental.jmir.org/2023/1/e46550 |
| HRV | Task-related HRV slightly lower (g = 0.20); resting HRV no difference | Mostly children | Watch (within person only) | Moderate | Robe 2019; Koenig 2016 |
| App response time | Slower (d = 1.05) and more variable (d = 0.84) response to notifications | 20 ADHD vs 20 | **App itself** | Weak–moderate | Sankesara et al. 2025, JMIR Form Res — https://formative.jmir.org/2025/1/e54531 |
| Mind-wandering | Linked to lower mood in daily life | 101 adults (80 women) | Check-in | Weak–moderate | Ain et al. 2025, J Atten Disord |
| Time perception | Timing differences in 55 studies | Mixed | Lab task only | Strong (existence) | Marx et al. (meta-analysis) |
| Sensory sensitivity | 30 studies (23 children, 7 adults). Hypersensitivity OR 9.0 (95% CI 2.92–27.71, 9 studies), in children and adults. Hyposensitivity OR 9.71 (2.80–33.61, 5 studies), only in adults. Sensory seeking: no difference in adults | Children and adults | Check-in; noise untested | Moderate (meta-analysis; **verified in the paper**) | Jurek et al. 2025, J Am Acad Child Adolesc Psychiatry, doi 10.1016/j.jaac.2025.02.019 |
| Insomnia and emotions | Insomnia with emotion-regulation difficulty (n = 1,414) | Adults with ADHD | Check-in + watch sleep | **Original not found** (only a PsyPost report, Jul 2026); don't cite | Sørensen et al., J Affect Disord 2026 |
| Insomnia and emotions (verified alternatives) | (a) Emotion-regulation difficulty higher in ADHD and correlated with sleep quality (PSQI); sleep quality itself not different (39 vs 37 adults). (b) Being female, higher sleep reactivity and more ADHD symptoms predicted insomnia severity in adult ADHD | Adults | Check-in + watch sleep | Weak–moderate | (a) Dolapoglu et al. 2025, BMC Psychiatry — https://pmc.ncbi.nlm.nih.gov/articles/PMC12039221/; (b) https://pmc.ncbi.nlm.nih.gov/articles/PMC11794806/ |
| Rejection sensitivity | Qualitative only | 5 students | Check-in | Weak | Rowney-Smith et al. 2026, PLoS One |
| Fatigue | No ADHD-specific study found | — | Check-in | None | — |
| Mindfulness (support) | Self-rated symptoms SMD 0.48 (0.19–0.76); high heterogeneity | Adults with ADHD, 10 studies | App + check-in | Moderate | Kim & Jung 2025, Medicine — https://pmc.ncbi.nlm.nih.gov/articles/PMC12440486/ |
| Slow breathing / HRV biofeedback (support) | Stress and anxiety g = 0.83 vs control | Non-ADHD, 24 studies | App + watch | Strong, not ADHD | Goessl, Curtiss, Hofmann 2017, Psychol Med |
| Morning light (support) | Body clock earlier by 31 min; linked to lower symptoms | Adults with ADHD, pilot | Watch sleep midpoint, daylight | Weak | J Psychiatr Res 2017;91:105–110 |
| Melatonin (doctor topic) | Body clock earlier by 1 h 28 min; symptoms −14% | 51 adults | — | Moderate (RCT) | van Andel et al. 2021 |
| Music (support) | Mostly benefits; mostly children; inconsistent | 20 studies | App | Weak | Saville et al. 2025, Behav Sci |

**What follows for the symptom map:**
- The watch is strongest for **sleep regularity and timing** (and illness and the cycle, already in v1.5).
- Emotions, attention, mind-wandering, time blindness, rejection sensitivity and fatigue need the **check-in**.
- Restlessness can't be promised from the watch in adults.
- The app can measure **response time to its own reminders**.
- Cycle effects are "patterns worth tracking", not proven mechanisms.
- **Support:** mindfulness and slow breathing are best backed; music is a preference option.

## 1c. Correlation map (run 8 Dec 2026, `scripts/step1c_correlation_map.py`)

**Method:**
- Within-person (repeated-measures) correlation between each daily self-report label and each watch signal, on the same day and from today's signal to tomorrow's label.
- People need 14+ paired days. CI: bootstrap over people. q: Benjamini–Hochberg over all 760 tests.
- "Robust" = q < 0.05 and the CI excludes 0.
- Datasets: PMData, LifeSnaps, IFH, OpenMHC (hourly), RELAX, fem-state, HRV + sleep diary (Sci Data 2025).
- The Finnish loneliness dataset is still downloading; add it with a rerun.
- Results: `reports/results/step1c_correlation_map.csv`, `..._summary.json`.

**Findings:**
- **All links are small:** the largest within-person |r| is 0.22. 69 of 760 tests are robust.
- **Sleep links most** (duration, efficiency, timing, irregularity):
    - PMData: sleep minutes with self-rated sleep quality r = 0.22 [0.15, 0.29], with fatigue r = 0.20; sleep efficiency with sleep quality r = 0.18.
    - IFH: later sleep onset → less alert the next day, r = −0.11.
    - fem-state: irregular sleep (7-night SD) → more fatigue the next day, r = 0.07.
- **Activity (steps, active minutes) goes with better days** (readiness, positive mood, happiness) in PMData, IFH, LifeSnaps and OpenMHC, r ≈ 0.08–0.17, also the next day. The direction is unclear (a good day may cause the activity).
- **Resting heart rate goes with body symptoms:** fem-state cramps (next day r = 0.18) and sore breasts (r = 0.15), most likely the cycle.
- **No robust link:** HRV, respiratory rate, walking heart rate, daytime and night heart rate, daytime light (HRV-diary set), onset SD.
- **Emotions** (sad, tense, irritable, nervous, stress, mood swings) and **attention** (IFH "attentive", r ≤ 0.07): weak or none.

**Implication:**
- The watch can follow **sleep and its regularity, activity level, and cycle-related body signals**.
- Emotions, stress and attention must come from the **check-in**.
- These are population-average within-person links, small. They support "context" in reports, not prediction of a symptom from the watch alone.
