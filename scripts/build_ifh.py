"""IFH Affect (UC Irvine, 2020-21): 24 adults, Oura ring + daily PANAS check-in, -> the shared daily table.

Reads straight from ../datasets/ifh_affect.zip (8.6 GB; only the small daily files are opened, nothing is extracted).
Writes data/interim/daily_ifh.parquet (per-person data: never share).

Columns used
  oura/sleep.csv     total (s) -> sleep_min; hr_lowest -> rhr; rmssd -> hrv (hrv_type 'rmssd');
                     efficiency -> sleep_eff; temperature_delta -> temp_night (Oura's skin-temperature deviation, °C);
                     bedtime_start_timestamp + onset_latency -> sleep_onset_h; bedtime_end_timestamp -> date (wake date)
  oura/activity.csv  steps; low+medium+high (min) -> active_min; inactive (min) -> sedentary_min;
                     non_wear >= 600 min -> the day's activity set to missing
  ema/daily.csv      20 PANAS items, each a 0-100 slider (Watson, Clark & Tellegen 1988 item list);
                     NA = mean of the 10 negative items, PA = mean of the 10 positive items;
                     badness = NA - PA (higher = worse day); date = local date of submission (America/Los_Angeles)
The dataset has no sex column in these files, so sex is left empty. Timestamps are epoch ms (UTC); the study was run
in California, so dates use America/Los_Angeles (our assumption).

Usage: python scripts/build_ifh.py
"""
import sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bw.config import DATASETS, DATA_OUT
from bw.loaders import _finish

TZ = "America/Los_Angeles"
NEG = ["Afraid", "Ashamed", "Distressed", "Guilty", "Hostile", "Irritable", "Jittery", "Nervous", "Scared", "Upset"]
POS = ["Active", "Alert", "Attentive", "Determined", "Enthusiastic", "Excited", "Inspired", "Interested", "Proud", "Strong"]


def local(ms):
    return pd.to_datetime(pd.to_numeric(ms, errors="coerce"), unit="ms", utc=True).dt.tz_convert(TZ)


def load_ifh(path=DATASETS / "ifh_affect.zip"):
    z = zipfile.ZipFile(path); names = set(z.namelist())
    people = sorted({n.split("/")[0] for n in names if n.startswith("par_")}, key=lambda p: int(p.split("_")[1]))
    out = []
    for p in people:
        parts = []
        if f"{p}/oura/sleep.csv" in names:
            s = pd.read_csv(z.open(f"{p}/oura/sleep.csv"))
            end, start = local(s["bedtime_end_timestamp"]), local(s["bedtime_start_timestamp"])
            onset = start + pd.to_timedelta(pd.to_numeric(s["onset_latency"], errors="coerce").fillna(0), unit="s")
            h = onset.dt.hour + onset.dt.minute / 60
            sl = pd.DataFrame({"date": end.dt.tz_localize(None).dt.normalize(),
                               "sleep_min": pd.to_numeric(s["total"], errors="coerce") / 60,
                               "rhr": pd.to_numeric(s["hr_lowest"], errors="coerce"),
                               "hrv": pd.to_numeric(s["rmssd"], errors="coerce"),
                               "sleep_eff": pd.to_numeric(s["efficiency"], errors="coerce"),
                               "temp_night": pd.to_numeric(s["temperature_delta"], errors="coerce"),
                               "sleep_onset_h": h.where(h < 12, h - 24)})
            sl.loc[sl["sleep_min"] < 60, ["sleep_min", "sleep_eff", "sleep_onset_h"]] = np.nan   # naps / fragments
            sl.loc[sl["rhr"] <= 0, "rhr"] = np.nan; sl.loc[sl["hrv"] <= 0, "hrv"] = np.nan
            # one row per wake date: keep the longest sleep
            sl = sl.sort_values("sleep_min").drop_duplicates("date", keep="last")
            parts.append(sl.set_index("date"))
        if f"{p}/oura/activity.csv" in names:
            a = pd.read_csv(z.open(f"{p}/oura/activity.csv"))
            ac = pd.DataFrame({"date": pd.to_datetime(a["date"]).dt.normalize(),
                               "steps": pd.to_numeric(a["steps"], errors="coerce"),
                               "active_min": a[["low", "medium", "high"]].apply(pd.to_numeric, errors="coerce").sum(axis=1),
                               "sedentary_min": pd.to_numeric(a["inactive"], errors="coerce")})
            nw = pd.to_numeric(a["non_wear"], errors="coerce") >= 600
            ac.loc[nw.values, ["steps", "active_min", "sedentary_min"]] = np.nan
            parts.append(ac.drop_duplicates("date", keep="last").set_index("date"))
        if f"{p}/ema/daily.csv" in names:
            e = pd.read_csv(z.open(f"{p}/ema/daily.csv"))
            it = e[NEG + POS].apply(pd.to_numeric, errors="coerce")
            em = pd.DataFrame({"date": local(e["submission_timestamp"]).dt.tz_localize(None).dt.normalize(),
                               "lab_na": it[NEG].mean(axis=1), "lab_pa": it[POS].mean(axis=1)})
            for c in ["Upset", "Nervous", "Irritable", "Attentive", "Alert", "Determined"]:
                em[f"lab_{c.lower()}"] = it[c]
            em["badness"] = em["lab_na"] - em["lab_pa"]
            em = em[it.notna().sum(axis=1) >= 15]
            parts.append(em.drop_duplicates("date", keep="last").set_index("date"))
        if not parts:
            continue
        d = pd.concat(parts, axis=1).reset_index().rename(columns={"index": "date"})
        d["person_id"] = f"ifh_{p}"; d["dataset"] = "ifh"; d["hrv_type"] = "rmssd"
        out.append(d)
    return _finish(pd.concat(out, ignore_index=True))


if __name__ == "__main__":
    df = load_ifh()
    df.to_parquet(DATA_OUT / "daily_ifh.parquet", index=False)
    n_lab = df.groupby("person_id")["badness"].count()
    print(f"people {df.person_id.nunique()}, days {len(df)}, rated days {int(n_lab.sum())}, "
          f"people with >=20 rated days {(n_lab >= 20).sum()}")
    print(df[["rhr", "hrv", "sleep_min", "sleep_onset_h", "sleep_eff", "steps", "active_min", "temp_night", "badness"]]
          .describe().T[["count", "mean", "std", "min", "max"]].round(2).to_string())
