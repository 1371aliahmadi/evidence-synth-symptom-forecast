# Reproducibility pass (9 Dec 2026)

Rule: every number comes from a saved script that can be rerun.
An audit of the project chat listed calculations that were done with inline commands only. Each one below is now a script in `scripts/`, was rerun on the laptop on 9 Dec 2026, and its output is in `reports/results/` (or `reports/logs/`).

| Earlier number (where it was used) | Script | Rerun result | Verdict |
|---|---|---|---|
| Symptom map: 760 tests, 80 significant, 69 robust, largest \|r\| 0.22 | `repro_step1c_summary.py` | 760 / 80 / 69 / 0.217 | Same |
| v1.5 source tags 58 / 23 / 8 / 6 / 4 (slide) | `repro_source_tag_counts.py` | 99 entries: Ours 58; Lit 23 (= Lit 18 + Lit (partial) 4 + Lit + Ours 1); Axis 8; Design 6; Calibrated 4 | Same. v1.6: 135 entries, 6 Assume |
| OpenMHC series counts (step 1 report) | `repro_openmhc_counts.py` | All 7 Watch series identical; happiness 1,745 people, **25,527 person-days** (27,428 entries) | **Corrected** in STEP1_RESEARCH.md ("27,428 days" was entries, not days) |
| C-PASS: 20 subjects, 12,432 rows | `repro_cpass_convert.py` | 20 subjects, 12,432 rows, 6 columns | Same. The original .rda files are no longer in the folder, so the conversion itself cannot be rerun (download again to rerun) |
| Cycle false-alarm simulation (phase 17b; text file typed by hand) | `phase17b_null_simulation.py` → `reports/logs/phase17b_null_simulation_rerun.txt` | 0: 0.022 / 0.054 / 0.02 / 0.014; 0.5: 0.026 / 0.058 / 0.024 / 0.02; 0.8: 0.06 / 0.076 / 0.056 / 0.05 | Identical |
| Cycle power simulation (phase 17c; typed by hand) | `phase17c_power.py` → `reports/logs/phase17c_power_rerun.txt` | 16 rows | Identical (only the header line differed) |
| v1.5 hand calibrations (restart factor 0.5, state carry-over 0.15, item noise 0.95, workout active 26) | `repro_v1_5_calibrations.py` (frozen generator, 300 women × 180 days, seed 11) | Restart 0.35 → check-in rate 0.52, final 0.5 → 0.58 (full 2,000-women run 0.60; real 0.59–0.75). Carry-over 0.35 → rating lag-1 0.33, final 0.15 → 0.19 (real 0.11–0.24). Item noise 0.55 → inter-item 0.62, final 0.95 → 0.39 (real 0.31–0.37). Active: 73 − 6,400 × 7.35/1,000 = 26.0 | Direction and choice confirmed. Exact old numbers differ from the chat notes (0.53, 0.39, 0.59; different sample). Inter-item r at the final setting is slightly above the real range |

## Not turned into scripts (and why)

- File inspections that produced no reported number (zip listings, column names, smoke tests of new model libraries).
- Exploratory diagnostics that were replaced by saved scripts (phase 17 `diag17` → `phase17b_null_simulation.py`; fem-state data-quality checks → `phase13_femstate.py`).
- Checks after the folder move (scaffold): replaced by `tests/run_all.py`.

## Still open

- **Evidence file for paper numbers** (Ali's rule, 9 Dec): exact table row or sentence, page, citation, link, ideally a screenshot of the PDF table. Planned for step 9.
- The full chat audit read only part of the earlier turns in detail; anything else found later gets the same treatment.
