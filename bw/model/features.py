"""Features for the four benchmark questions, built only from data a real app would have on day t (no peeking ahead).

Per day (Q1 hard tomorrow, Q3 ill today):
  - check-in: harder-day score (minus mean of the 5 items) today, its z and percentile vs her own previous 28 days,
    recent means and slope, missing days, today's 'hard by her own rule' flag, items, overwhelm, pain, caffeine,
    'harder than usual?', medication taken
  - watch: each signal today as z vs her own previous 28 days, yesterday's z, 3-day mean z, worn or not
  - cycle from her period log only: days since period start, estimated days to the next one, tomorrow's window,
    and her own average harder-day z in tomorrow's window over past cycles (personal cycle profile so far)
  - calendar: tomorrow's weekday; sign-up facts: adhd, medication, hormonal contraception, ASRS-18, WURS, age
Two feature sets: FULL (everything) and TRANSFER (only what every real dataset also has: composite score, its z,
watch z-scores, missingness, weekday, cycle features) for the real-data tests.
Per woman (Q2 cycle pattern, Q4 PMDD): window profile of her harder-day z over all 180 days, consistency across
cycles, engine personal-pattern test result.
"""
import numpy as np, pandas as pd

ITEMS = ["mood", "calm", "energy", "focus", "task_start"]
WATCH = ["rhr", "hrv_sdnn", "sleep_min", "sleep_onset_h", "sleep_eff", "steps", "active_min", "wrist_temp_delta"]
WINDOWS = ["period_1_3", "days_4_8", "week_before", "rest"]
MED = {"full": 1.0, "reduced": 0.5, "skipped": 0.0}


def _past_stats(s, w=28, minp=7):
    """mean and sd of the previous w days (today excluded)."""
    r = s.shift(1).rolling(w, min_periods=minp)
    return r.mean(), r.std()


def _past_pct(s, w=28, minp=7):
    """share of the previous w observed days that were lower than today (today's percentile in her own history)."""
    v = s.values; out = np.full(len(v), np.nan)
    for t in range(len(v)):
        if np.isnan(v[t]):
            continue
        past = v[max(0, t - w):t]; past = past[~np.isnan(past)]
        if len(past) >= minp:
            out[t] = (past < v[t]).mean()
    return out


def _hard_rule(s, w=28, minp=10):
    """her own rule on observed scores: worst 20% of her previous 28 days and above their median (same as hard_rated)."""
    v = s.values; out = np.full(len(v), np.nan)
    for t in range(len(v)):
        if np.isnan(v[t]):
            continue
        past = v[max(0, t - w):t]; past = past[~np.isnan(past)]
        if len(past) >= minp:
            out[t] = float(v[t] >= np.quantile(past, 0.8) and v[t] > np.median(past))
    return out


def _cycle_from_log(bleeding):
    """period starts from her own log; days since start, estimated cycle length so far, estimated days to next start."""
    flow = (np.asarray(bleeding) == "flow")
    starts = [t for t in range(len(flow)) if flow[t] and (t == 0 or not flow[t - 1])]
    T = len(flow); since = np.full(T, np.nan); est_len = np.full(T, np.nan)
    for t in range(T):
        past = [s for s in starts if s <= t]
        if past:
            since[t] = t - past[-1] + 1                                  # 1 = first period day
            lens = np.diff(past)
            lens = lens[(lens >= 21) & (lens <= 45)]
            est_len[t] = np.median(lens) if len(lens) else 29.0
    to_next = est_len - since + 1
    return since, est_len, to_next, starts


def _window(since, to_next):
    w = np.full(len(since), "rest", dtype=object)
    w[np.isnan(since)] = "unknown"
    w[(to_next >= 1) & (to_next <= 7)] = "week_before"
    w[(since >= 4) & (since <= 8)] = "days_4_8"
    w[(since >= 1) & (since <= 3)] = "period_1_3"
    return w


def daily_features(P, D):
    """one row per woman per day with features as of that day; label columns are added by the caller."""
    P = P.set_index("person_id")
    rows = []
    for pid, g in D.groupby("person_id", sort=False):
        g = g.sort_values("day").reset_index(drop=True)
        p = P.loc[pid]
        f = pd.DataFrame({"person_id": pid, "day": g.day})
        bad = -g[ITEMS].mean(axis=1)
        m28, s28 = _past_stats(bad)
        f["bad"] = bad
        f["bad_z"] = (bad - m28) / s28.replace(0, np.nan)
        f["bad_pct"] = _past_pct(bad)
        f["hard_today"] = _hard_rule(bad)
        bz = f["bad_z"]
        f["bad_z_lag1"] = bz.shift(1); f["bad_z_lag2"] = bz.shift(2)
        f["bad_z_mean3"] = bz.rolling(3, min_periods=1).mean(); f["bad_z_mean7"] = bz.rolling(7, min_periods=2).mean()
        f["bad_trend"] = bz.rolling(3, min_periods=1).mean() - bz.shift(3).rolling(4, min_periods=1).mean()   # last 3 days vs the 4 before
        f["hard_rate_past"] = pd.Series(f["hard_today"]).shift(1).rolling(28, min_periods=5).mean()
        ci = g["checked_in"].astype(float)
        f["checked_today"] = ci
        f["checkin_rate28"] = ci.shift(1).rolling(28, min_periods=7).mean()
        last = np.full(len(g), np.nan); k = np.nan
        for t in range(len(g)):
            k = 0 if ci[t] == 1 else (k + 1 if not np.isnan(k) else np.nan); last[t] = k
        f["days_since_checkin"] = last
        for it in ITEMS + ["overwhelm"]:
            m, s = _past_stats(g[it].astype(float))
            f[f"{it}_z"] = (g[it] - m) / s.replace(0, np.nan)
        f["pain"] = g["pain"]; f["caffeine"] = g["caffeine"]; f["hard_self"] = g["hard_self"]
        f["med_taken"] = g["medication_taken"].map(MED)
        for c in WATCH:
            x = g[c].astype(float)
            m, s = _past_stats(x)
            z = (x - m) / s.replace(0, np.nan)
            f[f"{c}_z"] = z; f[f"{c}_z_lag1"] = z.shift(1); f[f"{c}_z_mean3"] = z.rolling(3, min_periods=1).mean()
        f["worn"] = g["rhr"].notna().astype(float)
        since, est_len, to_next, _ = _cycle_from_log(g["bleeding"])
        f["cyc_since"] = since; f["cyc_to_next"] = to_next; f["cyc_len_est"] = est_len
        wt = _window(since + 1, to_next - 1)                          # tomorrow's window
        for w in WINDOWS:
            f[f"tom_{w}"] = (wt == w).astype(float)
        # her own average harder-day z in each window so far (past days only), read for tomorrow's window
        wtoday = _window(since, to_next)
        prof = np.full(len(g), np.nan)
        hist = {w: [] for w in WINDOWS}
        for t in range(len(g)):
            w_t = wt[t]
            if w_t in hist and len(hist[w_t]) >= 3:
                prof[t] = np.mean(hist[w_t])
            if wtoday[t] in hist and not np.isnan(f["bad_z"].iat[t]):
                hist[wtoday[t]].append(f["bad_z"].iat[t])
        f["tom_window_profile_z"] = prof
        dow_tom = (pd.to_datetime(g["date"]).dt.dayofweek.values + 1) % 7
        f["tom_dow_sin"] = np.sin(2 * np.pi * dow_tom / 7); f["tom_dow_cos"] = np.cos(2 * np.pi * dow_tom / 7)
        f["tom_weekend"] = (dow_tom >= 5).astype(float)
        f["adhd"] = p.adhd; f["medicated"] = float(p.medication != "none"); f["stimulant"] = float(p.medication == "stimulant")
        f["hormonal"] = float(p.contraception in ("pill", "hormonal_iud"))
        f["asrs18"] = p.asrs18_total; f["wurs"] = p.wurs_total; f["age"] = p.age
        rows.append(f)
    return pd.concat(rows, ignore_index=True)


DAILY_FEATURES = ['bad_z', 'bad_pct', 'hard_today', 'bad_z_lag1', 'bad_z_lag2', 'bad_z_mean3', 'bad_z_mean7', 'bad_trend', 'hard_rate_past', 'checked_today', 'checkin_rate28', 'days_since_checkin', 'mood_z', 'calm_z', 'energy_z', 'focus_z', 'task_start_z', 'overwhelm_z', 'pain', 'caffeine', 'hard_self', 'med_taken', 'rhr_z', 'rhr_z_lag1', 'rhr_z_mean3', 'hrv_sdnn_z', 'hrv_sdnn_z_lag1', 'hrv_sdnn_z_mean3', 'sleep_min_z', 'sleep_min_z_lag1', 'sleep_min_z_mean3', 'sleep_onset_h_z', 'sleep_onset_h_z_lag1', 'sleep_onset_h_z_mean3', 'sleep_eff_z', 'sleep_eff_z_lag1', 'sleep_eff_z_mean3', 'steps_z', 'steps_z_lag1', 'steps_z_mean3', 'active_min_z', 'active_min_z_lag1', 'active_min_z_mean3', 'wrist_temp_delta_z', 'wrist_temp_delta_z_lag1', 'wrist_temp_delta_z_mean3', 'worn', 'cyc_since', 'cyc_to_next', 'cyc_len_est', 'tom_period_1_3', 'tom_days_4_8', 'tom_week_before', 'tom_rest', 'tom_window_profile_z', 'tom_dow_sin', 'tom_dow_cos', 'tom_weekend', 'adhd', 'medicated', 'stimulant', 'hormonal', 'asrs18', 'wurs', 'age']

TRANSFER = ["bad_z", "bad_pct", "hard_today", "bad_z_lag1", "bad_z_lag2", "bad_z_mean3", "bad_z_mean7", "hard_rate_past",
            "checked_today", "checkin_rate28", "days_since_checkin", "worn",
            "rhr_z", "rhr_z_lag1", "rhr_z_mean3", "hrv_sdnn_z", "hrv_sdnn_z_lag1", "sleep_min_z", "sleep_min_z_lag1",
            "sleep_onset_h_z", "sleep_eff_z", "steps_z", "steps_z_lag1", "wrist_temp_delta_z",
            "tom_dow_sin", "tom_dow_cos", "tom_weekend"]
CYCLE = ["cyc_since", "cyc_to_next", "cyc_len_est"] + [f"tom_{w}" for w in WINDOWS] + ["tom_window_profile_z"]


def feature_sets(F):
    # only columns made by daily_features count as features; labels, truth and bookkeeping columns never do
    drop = {"person_id", "day", "bad", "is_point", "illness", "y", "y_true", "hard_rated", "hard_true", "state"}
    full = [c for c in F.columns if c not in drop and not c.startswith("y_") and c in DAILY_FEATURES]
    return {"full": full, "transfer": TRANSFER + CYCLE}


def woman_features(P, D, pattern_results=None):
    """one row per woman: her harder-day z profile by window over all days, consistency over cycles."""
    rows = []
    for pid, g in D.groupby("person_id", sort=False):
        g = g.sort_values("day").reset_index(drop=True)
        bad = -g[ITEMS].mean(axis=1)
        z = (bad - bad.mean()) / (bad.std() or np.nan)
        since, est_len, to_next, starts = _cycle_from_log(g["bleeding"])
        w = _window(since, to_next)
        r = {"person_id": pid, "n_cycles": max(len(starts) - 1, 0), "n_rated": int(bad.notna().sum())}
        for win in WINDOWS:
            r[f"z_{win}"] = float(np.nanmean(z[w == win])) if np.any((w == win) & z.notna()) else np.nan
        # per cycle: was the week before higher than the rest of that cycle? share of cycles where it was
        cyc = np.full(len(g), -1)
        for i, s in enumerate(starts):
            cyc[s:] = i
        wb, pp = [], []
        for i in range(len(starts) - 1):
            m = cyc == i
            a = z[m & (w == "week_before")]; b = z[m & (w == "rest")]; c = z[m & (w == "period_1_3")]
            if a.notna().sum() >= 2 and b.notna().sum() >= 2:
                wb.append(float(a.mean() > b.mean()))
            if c.notna().sum() >= 1 and b.notna().sum() >= 2:
                pp.append(float(c.mean() > b.mean()))
        r["wb_consistency"] = np.mean(wb) if wb else np.nan
        r["period_consistency"] = np.mean(pp) if pp else np.nan
        r["z_range"] = np.nanmax([r[f"z_{x}"] for x in WINDOWS]) - np.nanmin([r[f"z_{x}"] for x in WINDOWS]) \
            if any(not np.isnan(r[f"z_{x}"]) for x in WINDOWS) else np.nan
        rows.append(r)
    W = pd.DataFrame(rows).merge(P[["person_id", "adhd", "medication", "contraception", "asrs18_total", "wurs_total"]], on="person_id")
    W["natural"] = (~W.contraception.isin(["pill", "hormonal_iud"])).astype(int)
    W["medicated"] = (W.medication != "none").astype(int)
    if pattern_results is not None:
        W = W.merge(pattern_results, on="person_id", how="left")
    return W
