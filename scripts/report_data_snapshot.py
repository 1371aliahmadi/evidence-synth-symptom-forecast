"""Snapshot of the 6 real forecast datasets AFTER harmonisation (aggregates only; no rows leave the laptop).
Reads data/interim/phase24/F_<dataset>.parquet (the shared daily table built in phase 24).
Usage: python scripts/report_data_snapshot.py
Output: reports/results/data_snapshot.json, reports/figures/report/fig_data_coverage.png"""
import json
from pathlib import Path
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
NAMES = {"pmdata": "PMData", "lifesnaps": "LifeSnaps", "ifh": "IFH Affect", "openmhc_hourly": "OpenMHC", "femstate": "fem-state", "relax": "RELAX"}
DEVICE = {"pmdata": "Fitbit Versa 2", "lifesnaps": "Fitbit Sense", "ifh": "Oura ring", "openmhc_hourly": "Apple Watch", "femstate": "Fitbit", "relax": "HR / HRV sensor"}
LABEL = {"pmdata": "mood, stress, fatigue, readiness, sleep quality", "lifesnaps": "sad, tense, tired, happy, rested, alert",
         "ifh": "PANAS positive / negative (0-100)", "openmhc_hourly": "happiness 0-10", "femstate": "11 symptoms 0-6", "relax": "overall rating"}
SIG = {"Check-in score": "bad", "Resting HR": "rhr_z", "HRV": "hrv_sdnn_z", "Sleep length": "sleep_min_z", "Sleep onset": "sleep_onset_h_z",
       "Sleep efficiency": "sleep_eff_z", "Steps": "steps_z", "Wrist temperature": "wrist_temp_delta_z", "Period log (cycle)": "cyc_since"}
rows, cov = [], {}
for k, nm in NAMES.items():
    F = pd.read_parquet(ROOT / "data" / "interim" / "phase24" / f"F_{k}.parquet")
    lab = F.y.notna()
    rows.append({"dataset": nm, "device": DEVICE[k], "original labels": LABEL[k], "people": int(F.person_id.nunique()), "days": len(F),
                 "days with a hard-day label": int(lab.sum()), "hard-day rate": round(float(F.y[lab].mean()), 3)})
    cov[nm] = {s: round(100 * float(F[c].notna().mean()), 1) if c in F else 0.0 for s, c in SIG.items()}
out = {"note": "Aggregates of the harmonised daily tables (phase 24); % = share of days with a value", "datasets": rows, "coverage_pct": cov}
(ROOT / "reports" / "results" / "data_snapshot.json").write_text(json.dumps(out, indent=1))
C = pd.DataFrame(cov).T[list(SIG)]
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "savefig.dpi": 300, "savefig.bbox": "tight"})
fig, ax = plt.subplots(figsize=(7.2, 2.9))
im = ax.imshow(C.values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(C.shape[1])); ax.set_xticklabels(C.columns, rotation=35, ha="right"); ax.set_yticks(range(C.shape[0])); ax.set_yticklabels(C.index)
for i in range(C.shape[0]):
    for j in range(C.shape[1]):
        v = C.values[i, j]; ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5, color="white" if v > 60 else "#1a1a1a")
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label("% of days with a value")
ax.set_title("Real datasets after harmonisation: what each one has (empty = not measured; models see it as missing)", loc="left")
fig.savefig(ROOT / "reports" / "figures" / "report" / "fig_data_coverage.png"); print(pd.DataFrame(rows).to_string(index=False)); print(C.to_string())
