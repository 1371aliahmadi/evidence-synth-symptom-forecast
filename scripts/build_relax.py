"""Build data/interim/daily_relax.parquet from the RELAX dataset (Zenodo 10.5281/zenodo.18693288, CC BY 4.0; 31 working
adults, 6 weeks, wrist heartbeat intervals + evening questionnaire). RUNS ON ALI'S COMPUTER; reads straight from the zip.

Harder-day score ('badness', higher = worse) = mean of the 8 evening items about how the day felt (metadata/questionnaires.xlsx,
answers coded 1-7 from the left label to the right label; orientation checked by their correlations):
   afb-1 mood negative..positive (-), afb-2 excited..calm (-), afb-3 rather happy..rather unhappy (+),
   afb-8 missing satisfaction, afb-9 overwhelmed, afb-10 no control, afb-11 couldn't relax, afb-12 dark negative mood
   (strongly agree..strongly disagree: -)
Evening answers given before 10:00 count for the previous day (late answers after midnight).
Watch per day from heartbeat intervals (Europe/Vienna local time; intervals with the device's artifact flag removed,
300-2000 ms, and > 20% jumps from the previous interval removed):
   rhr = median heart rate from 00:00 to 06:00 (the night ending that morning); hrv = mean 5-minute SDNN in that window
   (Apple-style SDNN level differs, but every model uses within-person z-scores); worn = >= 2 h of clean beats that day.
   No sleep, steps or temperature (the movement files, 27 GB, are not used).
Usage: python scripts/build_relax.py ibi <first> <last>    (person index range, cached per person; < 3 min each call)
       python scripts/build_relax.py merge
"""
import sys, io, zipfile, json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT.parent / "datasets" / "RELAXDataset.zip"
OUT = ROOT / "data/interim" / "relax"; OUT.mkdir(parents=True, exist_ok=True)
TZ = "Europe/Vienna"
NEG = ["answers/afb-1-1", "answers/afb-2-1", "answers/afb-8-1", "answers/afb-9-1", "answers/afb-10-1", "answers/afb-11-1", "answers/afb-12-1"]
POS = ["answers/afb-3-1"]


def persons(z):
    return sorted({n.split("/")[2] for n in z.namelist() if "/data/" in n and n.endswith("ibi_data.parquet")}, key=int)


def ibi_daily(z, pid):
    d = pd.read_parquet(io.BytesIO(z.read(f"RELAXDataset/data/{pid}/ibi_data.parquet")))
    d = d[(~d.ibi_blocker) & d.ibi_ppi.between(300, 2000)].sort_values("timestamp")
    jump = (d.ibi_ppi / d.ibi_ppi.shift(1) - 1).abs()
    d = d[(jump <= 0.2) | jump.isna()]
    t = d.timestamp.dt.tz_convert(TZ)
    d = d.assign(local=t, date=t.dt.tz_localize(None).dt.normalize(), hour=t.dt.hour)
    worn_h = d.groupby("date").ibi_ppi.sum() / 3.6e6                      # hours of clean beats
    n = d[d.hour < 6].copy()
    n["win"] = n.local.dt.floor("5min")
    w = n.groupby(["date", "win"]).ibi_ppi.agg(["std", "count"]); w = w[w["count"] >= 100]
    out = pd.DataFrame({"worn_h": worn_h})
    out["rhr"] = n.groupby("date").ibi_ppi.median().rdiv(60000)
    out["hrv"] = w.groupby("date")["std"].mean()
    out.loc[out.worn_h < 2, ["rhr", "hrv"]] = np.nan
    return out.reset_index()


if __name__ == "__main__":
    z = zipfile.ZipFile(ZIP)
    if sys.argv[1] == "ibi":
        P = persons(z)
        for pid in P[int(sys.argv[2]):int(sys.argv[3])]:
            f = OUT / f"ibi_{pid}.parquet"
            if not f.exists():
                ibi_daily(z, pid).to_parquet(f, index=False)
            print("person", pid, "done", flush=True)
    else:
        a = pd.read_excel(io.BytesIO(z.read("RELAXDataset/questionnaire_responses.xlsx")), sheet_name="afb")
        u = pd.read_excel(io.BytesIO(z.read("RELAXDataset/questionnaire_responses.xlsx")), sheet_name="users")
        a["date"] = (pd.to_datetime(a.readable_date) - pd.Timedelta(hours=10)).dt.normalize()
        a["badness"] = pd.concat([-a[c] for c in NEG] + [a[c] for c in POS], axis=1).mean(axis=1)
        a = a.sort_values("readable_date").groupby(["user", "date"], as_index=False).badness.last()
        rows = []
        for pid in persons(z):
            f = OUT / f"ibi_{pid}.parquet"
            w = pd.read_parquet(f) if f.exists() else pd.DataFrame(columns=["date", "rhr", "hrv"])
            q = a[a.user == int(pid)][["date", "badness"]]
            m = pd.merge(w[["date", "rhr", "hrv"]], q, on="date", how="outer")
            m["person_id"] = pid; rows.append(m)
        D = pd.concat(rows, ignore_index=True)
        sex = u.set_index(u["id"].astype(str))["metadata_json/gender"]
        D["sex"] = D.person_id.map(sex).map({"w": "Female", "m": "Male"}); D["dataset"] = "relax"; D["hrv_type"] = "sdnn_5min_night"
        for c in ["sleep_min", "sleep_onset_h", "sleep_eff", "steps", "active_min", "sedentary_min", "temp_night", "temp_var"]:
            D[c] = np.nan
        D.to_parquet(ROOT / "data/interim" / "daily_relax.parquet", index=False)
        print(json.dumps({"people": int(D.person_id.nunique()), "rows": len(D), "rated_days": int(D.badness.notna().sum()),
                          "days_with_rhr": int(D.rhr.notna().sum()), "people_>=20_rated": int((D.groupby("person_id").badness.count() >= 20).sum()),
                          "sex_values": D.groupby("person_id").sex.first().value_counts(dropna=False).to_dict()}))
