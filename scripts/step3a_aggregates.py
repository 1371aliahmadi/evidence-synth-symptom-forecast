"""Step 3a: real-data aggregates for the v1.6 generator settings ('Ours' source tag). Aggregates only.

For each signal and sex: between-person mean and SD of person means, median within-person SD, median within-person
lag-1 autocorrelation, and for sleep the median 7-night SD. People need >= 14 days with the signal.
Signals: rhr, hrv (per hrv_type), sleep_min, sleep_onset_h, steps (LifeSnaps, PMData, IFH, OpenMHC hourly) and the
OpenMHC daily watch series respiratory rate, walking heart rate, stand time (+ within-person correlation with rhr).
Usage: python scripts/step3a_aggregates.py   -> reports/results/step3a_aggregates.json
"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from bw.config import DATA_OUT, RES

MIN_DAYS = 14


def stats(d, col, key="person_id"):
    s = d[[key, "date", col]].dropna()
    cnt = s.groupby(key).size(); s = s[s[key].isin(cnt[cnt >= MIN_DAYS].index)].sort_values([key, "date"])
    if s[key].nunique() < 5:
        return None
    g = s.groupby(key)[col]
    pm = g.mean(); wsd = g.std()
    ac = s.groupby(key)[col].apply(lambda x: x.autocorr(1) if x.std() > 0 else np.nan)
    out = {"people": int(len(pm)), "days": int(len(s)), "mean_of_person_means": round(float(pm.mean()), 3),
           "sd_between_people": round(float(pm.std()), 3), "median_within_sd": round(float(wsd.median()), 3),
           "median_lag1_autocorr": round(float(ac.median()), 3)}
    if col == "sleep_min":
        r7 = s.groupby(key)[col].transform(lambda x: x.rolling(7, min_periods=4).std())
        out["median_7night_sd"] = round(float(r7.groupby(s[key]).median().median()), 2)
    return out


res = {"note": "aggregates of real datasets; people with >= 14 days per signal", "by_dataset": {}}
for name in ["lifesnaps", "pmdata", "ifh", "openmhc_hourly"]:
    d = pd.read_parquet(DATA_OUT / f"daily_{name}.parquet")
    d["date"] = pd.to_datetime(d["date"])
    sexcol = d["sex"].astype(str).str.lower().str[0].map({"f": "female", "m": "male"})
    d["sexg"] = sexcol
    block = {}
    for sx in ["female", "male"]:
        ds = d[d.sexg == sx]
        if ds.person_id.nunique() < 5:
            continue
        sb = {}
        for col in ["rhr", "sleep_min", "sleep_onset_h", "steps"]:
            if col in ds:
                v = stats(ds, col)
                if v: sb[col] = v
        if "hrv" in ds:
            for ht, dh in ds.groupby("hrv_type"):
                v = stats(dh, "hrv")
                if v: sb[f"hrv_{ht}"] = v
        block[sx] = sb
    res["by_dataset"][name] = block

# OpenMHC daily watch series (respiratory rate, walking heart rate, stand time)
o = pd.read_parquet(DATA_OUT / "daily_openmhc.parquet",
                    columns=["person_id", "date", "sex", "rhr", "lab_watch_respiratoryrate", "lab_watch_walkingheartrateaverage",
                             "lab_watch_standtime"])
o["date"] = pd.to_datetime(o["date"]); o["sexg"] = o["sex"].astype(str).str.lower().str[0].map({"f": "female", "m": "male"})
om = {}
for sx in ["female", "male"]:
    os_ = o[o.sexg == sx]; sb = {}
    for col, nm in [("lab_watch_respiratoryrate", "resp_rate"), ("lab_watch_walkingheartrateaverage", "walking_hr"),
                    ("lab_watch_standtime", "stand_time")]:
        v = stats(os_, col)
        if v:
            s = os_[["person_id", col, "rhr"]].dropna()
            s = s.assign(a=s[col] - s.groupby("person_id")[col].transform("mean"),
                         b=s.rhr - s.groupby("person_id").rhr.transform("mean"))
            den = np.sqrt((s.a ** 2).sum() * (s.b ** 2).sum())
            v["within_corr_with_rhr"] = round(float((s.a * s.b).sum() / den), 3) if den > 0 else None
            sb[nm] = v
    om[sx] = sb
res["openmhc_daily_watch"] = om
(RES / "step3a_aggregates.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res)[:3000])
