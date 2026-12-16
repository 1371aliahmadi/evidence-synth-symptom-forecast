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

