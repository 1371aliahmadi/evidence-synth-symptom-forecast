# Steps 3c and 3d: synthetic v1.6 generated, checked, calibrated and frozen (9 Dec 2026)

SYNTHETIC data, not real people. Everything below comes from saved scripts and can be rerun on the laptop.

## How it was made

| What | Script | Output |
|---|---|---|
| Generate v1.6, fixed and randomised (2,000 women + 1,000 men × 180 days, seed 20261209) | `scripts/step3c_generate_v1_6.py` (calls `bw/synth/generator_v1_6.py` with `bw/synth/settings_v1_6.yaml`) | `data/synthetic/v1_6_fixed/`, `data/synthetic/v1_6_random/` (each with `run_info.json`: label SYNTHETIC, sha256 of generator and settings); log `reports/logs/step3c_generate_v1_6.log` |
| Realism checks, per version | `scripts/step3c_realism_checks.py v1_6_fixed` / `v1_6_random` / `v1_5`, then `summary` | `reports/results/step3c_realism_<version>_{signals,sex,targets,corr,behaviour}.csv`, `.json`, `step3c_realism_summary.csv` |
| Calibration of the restless and overload answers (step 3d) | `scripts/step3d_calibrate_v1_6.py` | `reports/results/step3d_calibrate_v1_6.json`; factors written into `settings_v1_6.yaml` |
| Freeze (step 3d) | `scripts/step3d_freeze_v1_6.py` | `data/synthetic/v1_6_fixed/FROZEN.json`, `data/synthetic/v1_6_random/FROZEN.json`; checked by `tests/run_all.py` |
| Real-data targets | `scripts/step3a_aggregates.py` (real data, on the laptop) | `reports/results/step3a_aggregates.json` |
| Paper-number arithmetic | `scripts/step3a_paper_arithmetic.py` | `reports/results/step3a_paper_arithmetic.json` |

## Results (fixed / randomised)

**1. Old signals vs real ranges (phase 20 rules):** fixed 0 of 16 checks off; randomised 1 of 16 off (temperature 7-day r 0.03 vs real 0.05–0.12, just outside). v1.5 reference: 0 of 8 off.

**2. New watch signals vs OpenMHC (women / men):** all within a few percent.

| Signal | Level synth (real) | Between SD | Within SD | Day-to-day r |
|---|---|---|---|---|
| Respiratory rate, women | 16.8 (16.7) | 2.58 (2.59) | 1.84 (1.82) | 0.23 (0.22) |
| Respiratory rate, men | 16.4 (16.2) | 2.67 (2.70) | 1.55 (1.53) | 0.26 (0.26) |
| Walking HR, women | 102.5 (102.2) | 12.2 (12.4) | 11.3 (11.2) | 0.17 (0.16) |
| Walking HR, men | 97.0 (96.8) | 11.4 (11.5) | 10.8 (10.8) | 0.18 (0.16) |
| Stand time, women | 1.57 (1.54) | 0.62 (0.64) | 0.75 (0.77) | 0.23 (0.24) |
| Stand time, men | 1.91 (1.91) | 0.69 (0.72) | 0.87 (0.89) | 0.23 (0.25) |

Men vs women go the right way: resting HR 60.0 vs 62.6 (real 60.4 vs 62.3), HRV higher, sleep shorter.
Inherited from v1.5 (not OpenMHC-specific): steps about 10,400 (OpenMHC 6,600; PMData 11,100) and sleep about 450 min (OpenMHC 511; LifeSnaps 400) sit inside the range across our datasets, not at OpenMHC's level.

**3. Paper values measured back from the data** (final, after step 3d; fixed / randomised; all in `step3c_realism_summary.csv`): sleep latency 17.0 min (target 17), ADHD +20.7 min (20.8), wake-ups 1.90 / SD 2.30 (1.9 / 2.3), noise 71.9 dBA / between SD 6.0 / ICC 0.25 (fixed), reminder ADHD ratio 1.70 (1.64), ADHD sleep spread ratios 1.29 / 1.18 / 1.16 (1.34 / 1.19 / 1.15; watch measurement error dilutes them), respiratory rate on illness days +0.47 of her own SD.

Restless and sensory overload answers, after calibration: restless ADHD gap 0.92 / 0.98 (target 0.96, gap / no-ADHD SD as in our Adler d), men vs women without ADHD 0.41 / 0.43 (0.47), sensory overload ADHD gap 1.15 / 1.17 (1.17). Combined vs inattentive-only is 1.83 on a pooled SD; in no-ADHD SD units the calibration gives +1.64 vs +0.12, a gap of 1.52 (target 1.53). The pooled-SD figure is larger because the combined group bunches at the top of the 1–5 scale (small SD).

**Step 3d calibration (Ali, 9 Dec):** the papers measured their gaps on questionnaire answers, so the generated answers are the right target. Before calibration the 1–5 answers showed 15–25% smaller gaps (5 answer steps shrink a continuous effect). `step3d_calibrate_v1_6.py` sets separate factors for combined (1.301), inattentive-only (1.071) and men without ADHD (0.975), and 1.114 for overload, on a separate calibration sample (900 women + 450 men, seed 31, not the v1.6 data). The restless link to the hidden state was lowered from 0.5 to 0.4.

**4. Same-day links within a person (women):** watch ↔ rating links stay small: largest |median r| = 0.11 (steps), real step 1c largest robust |r| = 0.22. Rating ↔ rating links are larger, as in real data: overall rating vs restless 0.32 (randomised 0.40), vs sensory overload 0.33 / 0.34; the real within-person inter-item r is 0.31–0.37 (phase 21). Before step 3d restless was 0.40 in fixed mode; lowering its link to 0.4 brought it into the real range. New guessed links: overload ~ noise 0.17; walking HR ~ RHR 0.20 (real 0.25); respiratory rate ~ RHR 0.10 (real 0.12).

**5. Cycle (naturally cycling women, luteal minus rest):** RHR +2.65 bpm (fem-state +2.5), HRV lower in 77%, temperature +0.19 °C (fem-state +0.14, Maijala +0.30). Same as v1.5.

**6. Check-ins:** rate 0.61 of days (real 0.59–0.75); formats 70.5 / 19.0 / 10.5%.

## Decisions taken (Ali, 9 Dec) and freeze

- Restless link lowered to 0.4; restless and overload answers calibrated to the published gaps (above).
- Randomised temperature 7-day r slightly low (0.03 vs 0.05–0.12): small, no change.
- **v1.6 frozen on 9 Dec 2026, before any model training.** Fingerprints in `FROZEN.json`; `tests/run_all.py` fails if the generator or settings change. Any change from now on needs a new version and a full rerun.
