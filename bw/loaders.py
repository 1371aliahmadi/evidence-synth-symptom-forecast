"""Loaders: each dataset -> the shared daily table (one row per person per day).

Shared columns (NaN where a dataset does not have the signal):
  dataset, person_id, date, sex ('F'/'M'/NaN)
  wearable : rhr, hrv, hrv_type, sleep_min, sleep_onset_h, sleep_eff, steps, active_min,
             sedentary_min, temp_night, temp_var
  labels   : badness (higher = worse day, dataset-specific raw score) + raw rating columns (lab_*)

Conventions
- `date` for sleep = the wake-up date (Fitbit's dateOfSleep convention).
- sleep_onset_h = clock hour of falling asleep, shifted so 23:30 -> -0.5 and 01:00 -> 1.0.
- `badness` is only defined *within* a dataset; it is z-scored per person later (bw.features).
"""
from __future__ import annotations
import io, json, zipfile
import numpy as np
import pandas as pd
from .config import DATASETS, OPENMHC

SHARED = ["dataset", "person_id", "date", "sex", "rhr", "hrv", "hrv_type", "sleep_min",
          "sleep_onset_h", "sleep_eff", "steps", "active_min", "sedentary_min",
          "temp_night", "temp_var", "badness"]


def _finish(df: pd.DataFrame) -> pd.DataFrame:
    for c in SHARED:
        if c not in df.columns:
            df[c] = np.nan
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    lab = [c for c in df.columns if c.startswith("lab_")]
    df = df[SHARED + lab].sort_values(["person_id", "date"]).reset_index(drop=True)
    return df.drop_duplicates(["person_id", "date"], keep="last")


def _onset_hour(ts: pd.Series) -> pd.Series:
    t = pd.to_datetime(ts, errors="coerce")
    h = t.dt.hour + t.dt.minute / 60
    return h.where(h < 12, h - 24)


# --------------------------------------------------------------------- PMData
def load_pmdata() -> pd.DataFrame:
    """PMData (Simula): Fitbit Versa 2 + daily PMSys wellness (1-5, higher = better; readiness 0-10).
    0 values in the 1-5 scales are treated as missing."""
    z = zipfile.ZipFile(DATASETS / "pmdata.zip")
    names = set(z.namelist())
    people = sorted({n.split("/")[0] for n in names if n.startswith("p") and "/" in n})
    rows = []
    for p in people:
        def js(f):
            n = f"{p}/fitbit/{f}"
            return json.loads(z.read(n)) if n in names else []
        day = {}
        def put(d, k, v):
            day.setdefault(pd.Timestamp(d).normalize(), {})[k] = v
        for r in js("resting_heart_rate.json"):
            v = r["value"].get("value")
            if v:  # 0 = no estimate
                put(r["dateTime"], "rhr", float(v))
        # main sleep per wake date = longest record
        sl = pd.DataFrame(js("sleep.json"))
        if len(sl):
            sl = sl.sort_values("minutesAsleep").groupby("dateOfSleep").tail(1)
            for _, r in sl.iterrows():
                put(r["dateOfSleep"], "sleep_min", float(r["minutesAsleep"]))
                put(r["dateOfSleep"], "sleep_eff", float(r["efficiency"]))
                put(r["dateOfSleep"], "sleep_onset_h", float(_onset_hour(pd.Series([r["startTime"]])).iloc[0]))
        st = pd.DataFrame(js("steps.json"))
        if len(st):
            st["d"] = pd.to_datetime(st["dateTime"]).dt.normalize()
            st["value"] = pd.to_numeric(st["value"], errors="coerce")
            for d, v in st.groupby("d")["value"].sum().items():
                put(d, "steps", float(v))
        mod = {pd.Timestamp(r["dateTime"]).normalize(): float(r["value"]) for r in js("moderately_active_minutes.json")}
        vig = {pd.Timestamp(r["dateTime"]).normalize(): float(r["value"]) for r in js("very_active_minutes.json")}
        for d in set(mod) | set(vig):
            put(d, "active_min", mod.get(d, 0) + vig.get(d, 0))
        for r in js("sedentary_minutes.json"):
            put(r["dateTime"], "sedentary_min", float(r["value"]))
        wn = f"{p}/pmsys/wellness.csv"
        if wn in names:
            w = pd.read_csv(z.open(wn))
            w["d"] = pd.to_datetime(w["effective_time_frame"], utc=True).dt.tz_localize(None).dt.normalize()
            for c in ["fatigue", "mood", "stress", "sleep_quality", "soreness"]:
                w[c] = w[c].where(w[c].between(1, 5))
            w["readiness"] = w["readiness"].where(w["readiness"].between(0, 10))
            w = w.groupby("d").last()
            for d, r in w.iterrows():
                for c in ["fatigue", "mood", "stress", "readiness", "sleep_quality"]:
                    put(d, f"lab_{c}", r[c])
        df = pd.DataFrame.from_dict(day, orient="index").rename_axis("date").reset_index()
        df["person_id"] = f"pmdata_{p}"
        rows.append(df)
    df = pd.concat(rows, ignore_index=True)
    df["dataset"] = "pmdata"
    # badness: mean of within-person z of mood, stress, fatigue, readiness (all higher = better) -> sign flip
    items = ["lab_mood", "lab_stress", "lab_fatigue", "lab_readiness"]
    zs = df.groupby("person_id")[items].transform(lambda s: (s - s.mean()) / s.std(ddof=0))
    df["badness"] = -zs.mean(axis=1, skipna=True).where(df[items].notna().any(axis=1))
    try:  # sex from participant overview, if readable
        ov = pd.read_excel(io.BytesIO(z.read("participant-overview.xlsx")), header=1)
        sexcol = [c for c in ov.columns if str(c).lower().startswith("gender")]
        if sexcol:
            m = dict(zip("pmdata_" + ov.iloc[:, 0].astype(str), ov[sexcol[0]].astype(str).str[0].str.upper()))
            df["sex"] = df["person_id"].map(m)
    except Exception:
        pass
    return _finish(df)


# ------------------------------------------------------------------ LifeSnaps
def load_lifesnaps() -> pd.DataFrame:
    """LifeSnaps (Zenodo, CC BY 4.0): Fitbit Sense daily table incl. SEMA mood flags (0/1)."""
    z = zipfile.ZipFile(DATASETS / "rais_anonymized.zip")
    d = pd.read_csv(io.BytesIO(z.read("rais_anonymized/csv_rais_anonymized/daily_fitbit_sema_df_unprocessed.csv")),
                    low_memory=False)
    out = pd.DataFrame({
        "dataset": "lifesnaps",
        "person_id": "lifesnaps_" + d["id"].astype(str),
        "date": d["date"],
        "sex": d["gender"].astype(str).str[0].str.upper().where(d["gender"].notna()),
        "rhr": d["resting_hr"], "hrv": d["rmssd"], "hrv_type": "rmssd",
        "sleep_min": d["minutesAsleep"], "sleep_eff": d["sleep_efficiency"],
        "steps": d["steps"],
        "active_min": d["moderately_active_minutes"].fillna(0) + d["very_active_minutes"].fillna(0),
        "sedentary_min": d["sedentary_minutes"],
        "temp_night": d["nightly_temperature"], "temp_var": d["daily_temperature_variation"],
    })
    out.loc[d["moderately_active_minutes"].isna() & d["very_active_minutes"].isna(), "active_min"] = np.nan
    neg, pos = ["SAD", "TENSE/ANXIOUS", "TIRED"], ["HAPPY", "RESTED/RELAXED", "ALERT"]
    answered = d[neg + pos + ["NEUTRAL"]].notna().any(axis=1)
    out["badness"] = (d[neg].fillna(0).sum(axis=1) - d[pos].fillna(0).sum(axis=1)).where(answered)
    for c in neg + pos:
        out["lab_" + c.lower().replace("/", "_")] = d[c]
    out["lab_stai_stress"] = np.nan  # surveys are not daily; kept out of v1
    return _finish(out)


# -------------------------------------------------------------------- OpenMHC
def load_openmhc() -> pd.DataFrame:
    """OpenMHC (Harvard Dataverse, research-only DUA): daily HealthKit series + daily happiness (0-10).
    v1 uses only data/labels/healthkit_daily.parquet (no minute/hourly archives)."""
    lab = OPENMHC / "data" / "labels"
    hk = pd.read_parquet(lab / "healthkit_daily.parquet")
    hk["date"] = pd.to_datetime(hk["date"]).dt.normalize()
    wide = hk.pivot_table(index=["user_id", "date"], columns="label", values="value", aggfunc="mean").reset_index()
    w = pd.read_parquet(lab / "labels_wide.parquet", columns=["user_id", "BiologicalSex"])
    sex = dict(zip(w["user_id"], w["BiologicalSex"].map({"Female": "F", "Male": "M"})))
    out = pd.DataFrame({
        "dataset": "openmhc",
        "person_id": "openmhc_" + wide["user_id"].astype(str),
        "date": wide["date"],
        "sex": wide["user_id"].map(sex),
        "rhr": wide.get("Watch_RestingHeartRate"),
        "hrv": wide.get("Watch_HeartRateVariabilitySDNN"), "hrv_type": "sdnn",
    })
    if "happiness" in wide:
        out["lab_happiness"] = wide["happiness"]
        out["badness"] = -wide["happiness"]
    for c in ["Watch_WalkingHeartRateAverage", "Watch_RespiratoryRate", "Watch_StandTime"]:
        if c in wide:
            out["lab_" + c.lower()] = wide[c]   # kept as extra columns, not shared features in v1
    return _finish(out)


# ----------------------------------------------------------------------- MPIS
def load_mpis() -> pd.DataFrame:
    """MPIS (Zenodo, CC BY 4.0): 60-day app diaries, no wearable. Used for the cycle module only."""
    d = pd.read_csv(DATASETS / "MPIS Study Data" / "cleaned_studyu_data.csv")
    keep = ["unique_id", "measurement_date", "current_day_of_study", "menstruating", "menstruation_day",
            "phase", "is_intervention", "pain", "tablets", "mood", "symptoms_count", "imputed"]
    d = d[[c for c in keep if c in d.columns]].copy()
    d["person_id"] = "mpis_" + d["unique_id"].astype(str)
    return d


# -------------------------------------------------------------- cycle lengths
def load_cycles() -> pd.DataFrame:
    """Creighton Model cycle lengths 1990-2013 (Univ. of Utah, CC BY-NC 3.0)."""
    d = pd.read_csv(DATASETS / "CrMcyclelength_share.csv", encoding="utf-8-sig")
    return d


# ------------------------------------------------------------ HYPERAKTIV etc.
def load_hyperaktiv():
    """HYPERAKTIV (Simula): patient_info + minute activity + RR intervals (ms) per patient."""
    z = zipfile.ZipFile(DATASETS / "hyperaktiv.zip")
    info = pd.read_csv(z.open("patient_info.csv"), sep=";")
    act, rr = {}, {}
    for n in z.namelist():
        if n.startswith("activity_data/") and n.endswith(".csv"):
            pid = int(n.split("_")[-1].split(".")[0])
            a = pd.read_csv(z.open(n), sep=";")
            a["t"] = pd.to_datetime(a["TIMESTAMP"], format="%m-%d-%Y %H:%M", errors="coerce")
            act[pid] = a.dropna(subset=["t"]).set_index("t")["ACTIVITY"].astype(float)
        elif n.startswith("hrv_data/") and n.endswith(".csv"):
            pid = int(n.split("_")[-1].split(".")[0])
            h = pd.read_csv(z.open(n), sep=";")
            rr[pid] = h["HRV"].astype(float).values
    return info, act, rr


def load_depresjon():
    """Depresjon (Simula): minute activity per person + scores.csv."""
    z = zipfile.ZipFile(DATASETS / "depresjon.zip")
    scores = pd.read_csv(z.open("data/scores.csv"))
    act = {}
    for n in z.namelist():
        if n.endswith(".csv") and ("/condition/" in n or "/control/" in n):
            pid = n.split("/")[-1].replace(".csv", "")
            a = pd.read_csv(z.open(n))
            a["t"] = pd.to_datetime(a["timestamp"])
            act[pid] = a.set_index("t")["activity"].astype(float)
    return scores, act
