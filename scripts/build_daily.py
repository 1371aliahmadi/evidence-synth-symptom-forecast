"""Phase 2: build the shared daily table for each dataset and a quality report.
Usage:  python scripts/build_daily.py [pmdata lifesnaps openmhc]
Writes data/interim/daily_<dataset>.parquet (never commit) and reports/results/data_quality.csv (aggregates only).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from bw.config import DATA_OUT, RES
from bw import loaders

LOADERS = {"pmdata": loaders.load_pmdata, "lifesnaps": loaders.load_lifesnaps, "openmhc": loaders.load_openmhc}

def quality(df):
    cols = ["rhr", "hrv", "sleep_min", "sleep_onset_h", "steps", "active_min", "temp_night", "badness"]
    per = df.groupby("person_id")
    q = {"dataset": df["dataset"].iloc[0], "persons": df["person_id"].nunique(), "person_days": len(df),
         "women": int(per["sex"].first().eq("F").sum()), "men": int(per["sex"].first().eq("M").sum()),
         "median_days_per_person": float(per.size().median()),
         "persons_with_>=20_labelled_days": int((per["badness"].count() >= 20).sum())}
    for c in cols:
        q[f"cover_{c}"] = round(float(df[c].notna().mean()), 3)
    return q

if __name__ == "__main__":
    names = sys.argv[1:] or list(LOADERS)
    rows = []
    qpath = RES / "data_quality.csv"
    if qpath.exists():
        old = pd.read_csv(qpath)
        rows = [r for r in old.to_dict("records") if r["dataset"] not in names]
    for n in names:
        df = LOADERS[n]()
        df.to_parquet(DATA_OUT / f"daily_{n}.parquet", index=False)
        q = quality(df)
        rows.append(q)
        print(n, q)
    pd.DataFrame(rows).to_csv(qpath, index=False)
