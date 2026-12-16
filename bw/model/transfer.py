"""TRANSFER features from any dataset in a common daily format, so models trained on synthetic data can be tested on real
data (and real data on each other). Same code paths as bw.model.features.daily_features for the TRANSFER and CYCLE
columns; check_same_as_synthetic() proves they give identical values on the synthetic data.

Common daily format (one row per person per day, days in order, gaps as rows with NaN):
  person_id, day (0..), bad (higher = harder day, NaN = no rating), rhr, hrv_sdnn, sleep_min, sleep_onset_h, sleep_eff,
  steps, wrist_temp_delta (any may be NaN), optional: dow (0 = Monday, of that day), bleeding ('flow'/'none'/NaN),
  weekend (0/1, used only when dow is missing)
"""
import numpy as np, pandas as pd
from bw.model.features import _past_stats, _past_pct, _hard_rule, _cycle_from_log, _window, WINDOWS, TRANSFER, CYCLE

TW = ["rhr", "hrv_sdnn", "sleep_min", "sleep_onset_h", "sleep_eff", "steps", "wrist_temp_delta"]
COLS = TRANSFER + CYCLE


def transfer_features(D):
    rows = []
    for pid, g in D.groupby("person_id", sort=False):
        g = g.sort_values("day").reset_index(drop=True)
        f = pd.DataFrame({"person_id": pid, "day": g.day})
        bad = g["bad"].astype(float)
        m28, s28 = _past_stats(bad)
        f["bad"] = bad
        f["bad_z"] = (bad - m28) / s28.replace(0, np.nan)
        f["bad_pct"] = _past_pct(bad)
        f["hard_today"] = _hard_rule(bad)
        bz = f["bad_z"]
        f["bad_z_lag1"] = bz.shift(1); f["bad_z_lag2"] = bz.shift(2)
        f["bad_z_mean3"] = bz.rolling(3, min_periods=1).mean(); f["bad_z_mean7"] = bz.rolling(7, min_periods=2).mean()
        f["hard_rate_past"] = pd.Series(f["hard_today"]).shift(1).rolling(28, min_periods=5).mean()
        ci = bad.notna().astype(float)
        f["checked_today"] = ci
        f["checkin_rate28"] = ci.shift(1).rolling(28, min_periods=7).mean()
        last = np.full(len(g), np.nan); k = np.nan
        for t in range(len(g)):
            k = 0 if ci[t] == 1 else (k + 1 if not np.isnan(k) else np.nan); last[t] = k
        f["days_since_checkin"] = last
        for c in TW:
            x = g[c].astype(float) if c in g else pd.Series(np.nan, index=g.index)
            m, s = _past_stats(x)
            z = (x - m) / s.replace(0, np.nan)
            f[f"{c}_z"] = z; f[f"{c}_z_lag1"] = z.shift(1); f[f"{c}_z_mean3"] = z.rolling(3, min_periods=1).mean()
        f["worn"] = g["rhr"].notna().astype(float) if "rhr" in g else 0.0
        if "bleeding" in g and g["bleeding"].notna().any():
            since, est_len, to_next, _ = _cycle_from_log(g["bleeding"].fillna("none"))
            f["cyc_since"] = since; f["cyc_to_next"] = to_next; f["cyc_len_est"] = est_len
            wt = _window(since + 1, to_next - 1); wtoday = _window(since, to_next)
            for w in WINDOWS:
                f[f"tom_{w}"] = (wt == w).astype(float)
            prof = np.full(len(g), np.nan); hist = {w: [] for w in WINDOWS}
            for t in range(len(g)):
                if wt[t] in hist and len(hist[wt[t]]) >= 3:
                    prof[t] = np.mean(hist[wt[t]])
                if wtoday[t] in hist and not np.isnan(f["bad_z"].iat[t]):
                    hist[wtoday[t]].append(f["bad_z"].iat[t])
            f["tom_window_profile_z"] = prof
        else:                                                            # no period log in this dataset
            for c in ["cyc_since", "cyc_to_next", "cyc_len_est", "tom_window_profile_z"] + [f"tom_{w}" for w in WINDOWS]:
                f[c] = np.nan
        if "dow" in g and g["dow"].notna().any():
            dt = (g["dow"].to_numpy(float) + 1) % 7
            f["tom_dow_sin"] = np.sin(2 * np.pi * dt / 7); f["tom_dow_cos"] = np.cos(2 * np.pi * dt / 7)
            f["tom_weekend"] = (dt >= 5).astype(float); f.loc[np.isnan(dt), "tom_weekend"] = np.nan
        else:
            f["tom_dow_sin"] = np.nan; f["tom_dow_cos"] = np.nan
            f["tom_weekend"] = g["weekend"].shift(-1).astype(float) if "weekend" in g else np.nan
        rows.append(f)
    return pd.concat(rows, ignore_index=True)


def add_target(F):
    """y = her own hard-day rule tomorrow (same rule as the synthetic hard_rated), from the observed 'bad' only."""
    F = F.sort_values(["person_id", "day"]).copy()
    F["y"] = F.groupby("person_id")["hard_today"].shift(-1)
    # tomorrow must be the next calendar day (rows are complete day grids, so shift(-1) is the next day)
    return F


def synth_common(P, D):
    """synthetic rows -> common daily format"""
    out = D[["person_id", "day"] + TW + ["bleeding"]].copy()
    out["bad"] = -D[["mood", "calm", "energy", "focus", "task_start"]].mean(axis=1)
    out["dow"] = pd.to_datetime(D["date"]).dt.dayofweek
    return out


def check_same_as_synthetic(P, D, cached, n=60):
    """recompute TRANSFER/CYCLE features for n synthetic women and compare with daily_features' cache"""
    ids = P.person_id.iloc[:n]
    a = transfer_features(synth_common(P, D[D.person_id.isin(ids)]))
    b = cached[cached.person_id.isin(ids)].sort_values(["person_id", "day"]).reset_index(drop=True)
    a = a.sort_values(["person_id", "day"]).reset_index(drop=True)
    diff = {c: float(np.nanmax(np.abs(a[c].to_numpy(float) - b[c].to_numpy(float)))) if np.isfinite(a[c].to_numpy(float)).any() else 0.0
            for c in COLS}
    nanmis = {c: int((a[c].isna() != b[c].isna()).sum()) for c in COLS}
    return {c: (diff[c], nanmis[c]) for c in COLS if diff[c] > 1e-9 or nanmis[c]}
