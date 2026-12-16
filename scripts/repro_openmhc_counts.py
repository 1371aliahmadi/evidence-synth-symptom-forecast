"""Reproducibility pass: what is in our OpenMHC copy (counts only, no rows leave the laptop).
First made ad hoc on 8 Dec 2026 (chat turn 710); numbers were typed into docs/STEP1_RESEARCH.md.
Counts per HealthKit daily label: raw rows, unique person-days, people.
Input : ../openmhc/openmhc-full/data/labels/healthkit_daily.parquet
Output: reports/results/repro_openmhc_counts.csv
Run   : python scripts/repro_openmhc_counts.py
"""
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
F = ROOT.parent / "openmhc" / "openmhc-full" / "data" / "labels" / "healthkit_daily.parquet"
d = pd.read_parquet(F, columns=["user_id", "label", "date"])
d["date"] = pd.to_datetime(d["date"]).dt.normalize()
rows = []
for lab, g in d.groupby("label"):
    rows.append({"label": lab, "raw_rows": len(g), "person_days": len(g[["user_id", "date"]].drop_duplicates()), "people": g.user_id.nunique()})
out = pd.DataFrame(rows).sort_values("people", ascending=False)
out.to_csv(ROOT / "reports" / "results" / "repro_openmhc_counts.csv", index=False)
print(out.to_string(index=False))
