"""Phase 3: within-person baselines and forecasting features.

Rolling z-score: today's value compared with the person's previous BASELINE_WINDOW days
(past only, so no information from the future leaks in). Personal baselines follow the
evidence that personal models beat global ones in wearable mood/ADHD work
(Jaques et al. 2017, PMLR 66; Arakawa et al. 2026, CalmReminder).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .config import BASELINE_WINDOW, BASELINE_MIN_DAYS

WEARABLE = ["rhr", "hrv", "sleep_min", "sleep_onset_h", "sleep_eff", "steps", "active_min",
            "sedentary_min", "temp_night", "hr_night"]   # hr_night: mean heart rate 00-06 (OpenMHC hourly, v1.1)


def complete_days(df: pd.DataFrame) -> pd.DataFrame:
    """Re-index each person to consecutive calendar days so rolling windows mean 'days'."""
    out = []
    for pid, g in df.groupby("person_id", sort=False):
        idx = pd.date_range(g["date"].min(), g["date"].max(), freq="D")
        g = g.set_index("date").reindex(idx)
        g.index.name = "date"
        g["person_id"] = pid
        g["dataset"] = g["dataset"].ffill().bfill()
        g["sex"] = g["sex"].ffill().bfill()
        out.append(g.reset_index())
    return pd.concat(out, ignore_index=True)


def rolling_z(df: pd.DataFrame, cols=WEARABLE, window=BASELINE_WINDOW, min_days=BASELINE_MIN_DAYS) -> pd.DataFrame:
    df = df.sort_values(["person_id", "date"]).copy()
    for c in cols:
        if c not in df or df[c].notna().sum() == 0:
            continue
        g = df.groupby("person_id")[c]
        mu = g.transform(lambda s: s.shift(1).rolling(window, min_periods=min_days).mean())
        sd = g.transform(lambda s: s.shift(1).rolling(window, min_periods=min_days).std())
        df[c + "_z"] = (df[c] - mu) / sd.replace(0, np.nan)
        df[c + "_z"] = df[c + "_z"].clip(-5, 5)
    # sleep regularity: SD of sleep onset over the last 7 days (Denyer et al. 2025: sleep variability in ADHD)
    if "sleep_onset_h" in df:
        df["onset_sd7"] = df.groupby("person_id")["sleep_onset_h"].transform(lambda s: s.rolling(7, min_periods=4).std())
    return df


def add_lags(df: pd.DataFrame, zcols: list[str]) -> pd.DataFrame:
    """3-day means of the z-scores (recent trend) and the badness of today (the daily check-in)."""
    df = df.sort_values(["person_id", "date"]).copy()
    for c in zcols:
        df[c + "_m3"] = df.groupby("person_id")[c].transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["badness_pz"] = df.groupby("person_id")["badness"].transform(lambda s: (s - s.mean()) / s.std(ddof=0))
    df["dow"] = df["date"].dt.dayofweek
    return df
