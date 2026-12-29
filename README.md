# Evidence-Grounded Synthetic Data for Wearable Health ML

Build a synthetic population whose every setting comes from a paper or from real data, use it to test
methods where the truth is known, and test the real forecasts only on real wearable datasets the model
never saw. **Case study:** women with ADHD and their menstrual cycle, with smartwatch data plus a
one-minute evening check-in.

**Research prototype.** Not a medical device and never a diagnosis. Real datasets are **not** included
(licences); everything synthetic is labelled SYNTHETIC. Built for the ECDF Berlin × Charité hackathon (2026).

![pipeline](reports/figures/report/fig_flow.png)

## Results

Score = AUROC (0.5 = guessing). "Like today" = tomorrow will be as hard as today, relative to her own last 28 days.

| Question | Data | Winner | Score | Baseline |
|---|---|---|---|---|
| Hard day tomorrow? | Real, 6 datasets, leave one dataset out | TabPFN v3 | 0.68 mean (0.61–0.81 per dataset) | "like today" 0.58–0.78; gain +0.027 (nested +0.025) |
| Any hard day in the next 3 days? | Real, 6 datasets | Stack (TabPFN, TabICL, AutoGluon, LightGBM) | gain +0.020 (nested +0.013) | "like today" 0.55–0.73 |
| Am I getting ill? | SYNTHETIC v1.7 | GRU over 28 days | 0.80 | resting-HR rule 0.59 |
| Does my cycle affect my ADHD? | SYNTHETIC v1.7 | Logistic on her cycle profile | finds 43% of patterns, 1.9% false alarms | statistical test alone 25% / 2.8% |
| Premenstrual (PMDD-like) pattern? | SYNTHETIC v1.7 | Stack (TabPFN, TabICL, LightGBM, logistic) | 0.91 | week-before rule 0.82 |
| ADHD self-check | Real, HYPERAKTIV (76 adults) | Logistic on ASRS + WURS | 0.82 (95% CI 0.71–0.90) | wrist data alone 0.37 |
| Period symptoms coming? (pilot) | Real, fem-state | LightGBM | sore breasts in 2 days 0.90 | "like today" 0.84; not significant after correction |

![real results](reports/figures/report/fig_q1_real.png)

### Findings
- **Her own check-ins carry the forecast.** Shuffling the check-in answers costs 0.18 AUROC; every watch
  signal costs ≤ 0.002. Watch-only models are near chance for hard days.
- **The watch matters where the body changes.** For illness, heart + breathing (0.088) and wrist temperature
  (0.059) are the strongest inputs.
- **Synthetic data test methods; they do not train the real forecast.** Models trained only on synthetic data
  lose to "like today" on real data (LightGBM −0.021), so synthetic data are used where the truth is known.
- **Some questions cannot be answered from one person's data.** Medication × cycle effects were found in 3.1%
  of affected women with 3.8% false alarms, so they go to the doctor report, not to an in-app claim.
- **Foundation models for tables help on small real data.** TabPFN v3 wins the real forecast; stacks win
  most synthetic questions. 7 model types and 5 hybrids were compared on every question.

![importance](reports/figures/step4d_importance.png)
*AUROC lost when one input group is shuffled ([full report](docs/REPORT_MASTER.md), Figure 10.3).*

## Method

```
papers + real-data aggregates → 143 settings (each with a source) → generator → models → tests → best model per question
                                                                          real datasets ↗ (train on 5, test on the 6th)
```

| Step | Where | What it does |
|---|---|---|
| Real data | `bw/loaders.py`, `scripts/build_*.py` | Harmonise 6 wearable datasets into one daily table; within-person z-scores against her last 28 days; missing signals stay missing |
| Hard-day label | `bw/features.py` | Her worst 20% of the last 28 rated days and above her median |
| Settings | `bw/synth/settings_v1_7.yaml` | 143 settings with value, range and source tag: own real data 65, literature 35 (+9 mixed), design 10, calibrated 7, experiment axis 7, assumption 8; about 45 sources |
| Generator | `bw/synth/generator_v1_7.py` | 2,000 women + 1,000 men × 180 days = 540,000 rows, seed 20261209, frozen with a fingerprint. Hidden daily state (mood, cycle, illness, medication, support) → watch signals and 1–5 check-ins with noise and missing days; `persons` / `daily` / `truth` tables |
| Realism checks | `scripts/step3c_realism_checks.py` | Synthetic levels, spreads and day-to-day correlations against the real datasets |
| Models | `scripts/step4b_*.py`, `bw/model/` | Logistic regression, LightGBM, MLP, GRU, TabPFN v3, TabICL v2, AutoGluon; hybrids: stack, GRU + LightGBM, rule + LightGBM, TabICL + ROCKET, real + synthetic |
| Tests | `scripts/step4b_real.py`, `step4c_checks.py` | Real: leave one dataset out plus a nested choice; synthetic: validation and a bench scored once, fixed and randomised settings |
| Importance | `scripts/step4d_importance.py` | Permutation importance per input group |
| App reference | `app_reference/`, `bw/fhir_export.py` | Streamlit demo, doctor PDF, HL7 FHIR export |

### Example: how one setting is built
| Setting | Value | Source |
|---|---|---|
| PMDD share | 31% with ADHD, 10% without | Broughton et al. 2025, survey of 715 women |
| PMDD week before the period | 1.3 SD worse (range 1.0–1.7) | real C-PASS daily diaries of 20 people |
| Cyclical pattern | 54% with ADHD, 0% without | Eisenlohr-Moul et al. 2026 (preprint); 0 of 29 women in fem-state |
| Sleep | 430 ± 45 min | our 6 real datasets |
| ADHD night-to-night sleep spread | × 1.34 | Denyer et al. 2025 |
| Resting HR on a stimulant dose | +4.5 bpm (3–6) | methylphenidate drug label |

Every setting and its source: [Appendix A2](docs/report_sections/A2_synthetic_settings.md).

## Real datasets (not included)

| Dataset | Device | People | Days with a hard-day label |
|---|---|---|---|
| PMData | Fitbit Versa 2 | 16 | 1,556 |
| LifeSnaps | Fitbit Sense | 43 | 1,692 |
| IFH Affect | Oura ring | 21 | 3,323 |
| OpenMHC | Apple Watch | 437 | 7,958 |
| fem-state | Fitbit | 43 | 2,714 |
| RELAX | HR / HRV sensor | 29 | 439 |

Plus HYPERAKTIV (ADHD self-check) and C-PASS diaries (PMDD setting). Download each from its own source under its
own licence; paths are set in `bw/config.py`. Only aggregate results are in this repo (`reports/results/`).

## Reproduce

```bash
conda create -n gsw python=3.12 && conda activate gsw
pip install -r requirements.txt          # GPU models also need torch, tabpfn, tabicl, autogluon
python tests/run_all.py                  # quick checks

python scripts/step3g_generate_v1_7.py   # SYNTHETIC v1.7 (fixed + randomised), then:
python scripts/step3h_freeze_v1_7.py
python scripts/step4b_features.py v1_7_fixed
python scripts/step4b_synth_models.py v1_7_fixed
python scripts/step4b_gpu.py synth v1_7_fixed      # GPU models and hybrids
python scripts/step4b_gpu.py real <dataset>        # needs the real datasets
python scripts/step4b_gpu.py report                # winners -> reports/results/step4b_final.json
python scripts/step4c_checks.py v1_7_fixed
python scripts/step4d_importance.py all
streamlit run app_reference/streamlit_app.py       # demo app
```
A small SYNTHETIC sample (20 people × 180 days) is in [`data/synthetic_sample/`](data/synthetic_sample/).
Every number in the report comes from a script in `scripts/` (index: [`scripts/README.md`](scripts/README.md)).

## Repository layout
```
bw/                   package: loaders, features, models, synthetic generator, cycle pattern, health flags, FHIR export
scripts/              one script per analysis step
data/synthetic_sample SYNTHETIC sample (persons, daily, truth)
reports/results/      aggregate results (json / csv)
reports/figures/      report figures and app concept screens
app_reference/        Streamlit reference app and doctor PDF
docs/                 full report, plans, results, evidence quotes
tests/                quick checks
```

## Limitations
- Synthetic results show what a method *can* find when an effect exists; they are not real-world accuracy.
- The real datasets are small, use different devices and rate mood differently; none has ADHD diagnoses together with daily wearable data.
- No real illness labels yet, so the illness check is tested on synthetic data only.
- fem-state has no stated source or ethics approval; its results are marked wherever they appear.
- The period-symptom result is a pilot: close, but not significant after correction for multiple tests.

## Documents
[Full report](docs/REPORT_MASTER.md) · [Reproducibility](docs/REPRODUCIBILITY.md) ·
[Experiment log](docs/EXPERIMENT_LOG.md) · [Real-data search plan](docs/STEP4A_PLAN.md) / [results](docs/STEP4A_RESULTS.md) ·
[Model comparison plan](docs/STEP4B_PLAN.md) / [results](docs/STEP4B_RESULTS.md) ·
[Support suggestions and evidence](docs/STEP6_SUPPORT_CANDIDATES.md)

## Built with
[TabPFN](https://github.com/PriorLabs/TabPFN) · [TabICL](https://github.com/soda-inria/tabicl) ·
[AutoGluon](https://auto.gluon.ai/) · [LightGBM](https://lightgbm.readthedocs.io/) · scikit-learn · PyTorch ·
[sktime](https://www.sktime.net/) (MiniRocket) · Streamlit · HL7 FHIR R4

## Author
Ali Ahmadi · MSc Data Science, BHT Berlin · MIT licence
