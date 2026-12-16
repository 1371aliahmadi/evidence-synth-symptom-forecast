"""Apple Health export -> the shared daily table (same columns as bw.loaders).

Export on iPhone: Health app -> profile picture -> Export All Health Data -> export.zip (contains export.xml).
Parsed record types (Apple HealthKit identifiers):
  RestingHeartRate, HeartRateVariabilitySDNN, StepCount, AppleExerciseTime, SleepAnalysis,
  AppleSleepingWristTemperature, MenstrualFlow
Steps: if Apple Watch records exist, only those are used (phone + watch would double count).
"""
from __future__ import annotations
import io, zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict
import numpy as np
import pandas as pd

HK = "HKQuantityTypeIdentifier"
TYPES = {HK + "RestingHeartRate": "rhr", HK + "HeartRateVariabilitySDNN": "hrv", HK + "StepCount": "steps",
         HK + "AppleExerciseTime": "active_min", HK + "AppleSleepingWristTemperature": "temp_night",
         "HKCategoryTypeIdentifierSleepAnalysis": "sleep", "HKCategoryTypeIdentifierMenstrualFlow": "menstrual",
         # v1.4 health flags: same signals as the OpenMHC models + home blood pressure + Apple's own heart alerts
         HK + "WalkingHeartRateAverage": "walk_hr", HK + "AppleStandTime": "stand_h", HK + "RespiratoryRate": "resp_rate",
         HK + "BloodPressureSystolic": "bp_sys", HK + "BloodPressureDiastolic": "bp_dia",
         "HKCategoryTypeIdentifierIrregularHeartRhythmEvent": "ev_irregular",
         "HKCategoryTypeIdentifierHighHeartRateEvent": "ev_high_hr"}


def _open(src) -> io.BufferedIOBase:
    """Accept a path, bytes or file-like for export.xml or export.zip."""
    if hasattr(src, "read"):
        data = src.read()
    elif isinstance(src, (bytes, bytearray)):
        data = bytes(src)
    else:
        data = open(src, "rb").read()
    if data[:2] == b"PK":
        z = zipfile.ZipFile(io.BytesIO(data))
        name = next(n for n in z.namelist() if n.endswith("export.xml"))
        return z.open(name)
    return io.BytesIO(data)


def parse_health_export(src) -> pd.DataFrame:
    recs = defaultdict(list)
    for _, el in ET.iterparse(_open(src), events=("end",)):
        if el.tag != "Record":
            continue
        t = el.get("type")
        if t in TYPES:
            recs[TYPES[t]].append((el.get("sourceName", ""), el.get("startDate"), el.get("endDate"), el.get("value")))
        el.clear()
    day = defaultdict(dict)

    def frame(key):
        d = pd.DataFrame(recs.get(key, []), columns=["src", "start", "end", "value"])
        if len(d):
            d["start"] = pd.to_datetime(d["start"].str[:19]); d["end"] = pd.to_datetime(d["end"].str[:19])
        return d

    for key, how in [("rhr", "mean"), ("hrv", "mean"), ("temp_night", "mean"), ("active_min", "sum"),
                     ("walk_hr", "mean"), ("stand_h", "sum"), ("resp_rate", "mean"), ("bp_sys", "mean"), ("bp_dia", "mean")]:
        d = frame(key)
        if len(d):
            d["value"] = pd.to_numeric(d["value"], errors="coerce")
            if key == "stand_h":
                d["value"] = d["value"] / 60.0          # Apple stand time is in minutes; OpenMHC models use hours/day
            for k, v in d.groupby(d["start"].dt.normalize())["value"].agg(how).items():
                day[k][key] = v
    for key in ["ev_irregular", "ev_high_hr"]:
        d = frame(key)
        for k, v in (d.groupby(d["start"].dt.normalize()).size().items() if len(d) else []):
            day[k][key] = v
    st = frame("steps")
    if len(st):
        watch = st["src"].str.contains("Watch", case=False)
        if watch.any():
            st = st[watch]
        st["value"] = pd.to_numeric(st["value"], errors="coerce")
        for k, v in st.groupby(st["start"].dt.normalize())["value"].sum().items():
            day[k]["steps"] = v
    sl = frame("sleep")
    if len(sl):
        asleep = sl[sl["value"].str.contains("Asleep", na=False)].copy()
        if len(asleep):
            asleep["mins"] = (asleep["end"] - asleep["start"]).dt.total_seconds() / 60
            # a night belongs to the wake-up date; shift by 12 h so that evening starts count to the next day
            asleep["night"] = (asleep["start"] + pd.Timedelta(hours=12)).dt.normalize()
            for k, g in asleep.groupby("night"):
                day[k]["sleep_min"] = g["mins"].sum()
                first = g["start"].min(); h = first.hour + first.minute / 60
                day[k]["sleep_onset_h"] = h - 24 if h >= 12 else h
    mf = frame("menstrual")
    if len(mf):
        bleed = mf[~mf["value"].str.contains("None", na=False)]
        for k in bleed["start"].dt.normalize().unique():
            day[k]["menstruating"] = 1
    df = pd.DataFrame.from_dict(day, orient="index").sort_index()
    df.index.name = "date"
    df = df.reset_index()
    df["dataset"] = "apple_health"; df["person_id"] = "me"; df["sex"] = np.nan
    return df


def synthetic_demo(days: int = 120, seed: int = 7) -> pd.DataFrame:
    """A clearly synthetic example person (not real data) so the app can be shown without an export."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=days)
    cyc = np.arange(days) % 29
    luteal = cyc >= 15
    hard = rng.random(days) < np.where((cyc <= 2) | (cyc >= 26), 0.35, 0.15)
    df = pd.DataFrame({
        "date": dates,
        "rhr": 60 + 1.2 * luteal + 1.5 * hard + rng.normal(0, 1.6, days),
        "hrv": 45 - 3 * luteal - 4 * hard + rng.normal(0, 6, days),
        "sleep_min": 420 - 35 * hard + rng.normal(0, 40, days),
        "sleep_onset_h": 0.3 + 0.6 * hard + rng.normal(0, 0.6, days),
        "steps": np.maximum(0, 7500 - 1500 * hard + rng.normal(0, 2200, days)),
        "active_min": np.maximum(0, 30 - 8 * hard + rng.normal(0, 12, days)),
        "temp_night": 0.25 * luteal + rng.normal(0, 0.12, days),
        "menstruating": ((cyc <= 4)).astype(float),
        "walk_hr": 98 + 2 * luteal + rng.normal(0, 4, days),
        "stand_h": np.clip(1.4 + rng.normal(0, 0.5, days), 0.1, None),
        "resp_rate": 15.5 + rng.normal(0, 0.8, days),
    })
    # synthetic check-in items (1 = bad ... 5 = good) with a clear premenstrual dip, so the demo shows the PMDD check
    pre = (cyc >= 22) & (cyc <= 28)
    for col, dip in [("mood", 1.8), ("calm", 1.6), ("energy", 1.2), ("focus", 1.4), ("task_start", 1.2)]:
        df[col] = np.clip(np.round(4 - dip * pre - 0.8 * hard + rng.normal(0, 0.5, days)), 1, 5)
    df["dataset"] = "synthetic_demo"; df["person_id"] = "demo"; df["sex"] = "F"
    return df
