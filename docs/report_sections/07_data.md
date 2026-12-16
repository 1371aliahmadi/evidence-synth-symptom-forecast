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
