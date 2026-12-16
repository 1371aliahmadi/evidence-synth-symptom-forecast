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
