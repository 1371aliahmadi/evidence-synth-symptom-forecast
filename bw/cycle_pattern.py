"""Personal cycle pattern: does THIS woman have cycle days that are reliably harder for her?

Why (replaces the fixed 'second half of the cycle is worse' assumption for check-ins):
- Eisenlohr-Moul et al. 2026 (medRxiv preprint, not peer-reviewed; 106 adults with ADHD, hormone-confirmed cycles):
  about 54% of the 87 tested one by one showed robust cyclical ADHD-symptom change, timing varied between people,
  worsening most often peaked at and after menses (not premenstrually), and the average effect was < 1% of daily variance.
- fem-state (our phase 13): first vs second half mood difference 0.00 on average; mood worst on period day 1.
So the app learns her own pattern and says nothing unless her own data shows one.

Method (our design):
- Four windows, defined from her period log: 'the week before your period' (days -7..-1 before the next start; only in
  completed cycles), 'period days 1-3', 'days 4-8', 'the rest of the cycle'.
- Score = her harder-day score (higher = worse), z-scored within her own data.
- Statistic = largest (window mean - mean of her other days) over the 4 windows.
- Null = shift her whole score series against her cycle days by a random offset (circular shift, at least 5 rated
  days; keeps day-to-day stickiness and slow drifts, breaks only the link to cycle day), 1,000 times; p = share of
  shifts with a statistic >= the real one (max over windows, so the 4 windows are already corrected for).
  (A first version rotated scores inside each cycle; it gave 12.6% false alarms on mismatched fem-state data, so it was
  replaced.) Simulation with no cycle effect (500 runs each, 90 days, 30% missing check-ins, 26-31-day cycles): share
  with p < 0.05 was 5.4% / 5.8% / 7.6% for day-to-day stickiness 0 / 0.5 / 0.8; with p < 0.02 it was 2.0% / 2.4% /
  5.6%. So we use p < 0.02 to keep false alarms at or below about 5%.
- Shown only if p < 0.02, difference >= 0.3 SD, and >= 2 completed cycles with >= 10 rated days each.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

WINDOWS = ["the week before your period", "period days 1-3", "days 4-8 of your cycle", "the rest of your cycle"]
MIN_CYCLES, MIN_DAYS_PER_CYCLE, MIN_EFFECT_SD, ALPHA = 2, 10, 0.3, 0.02


def windows(cday: pd.Series, to_next: pd.Series) -> pd.Series:
    """cday: 1 = first period day (NaN before the first logged start); to_next: days until the next start (NaN in the
    open last cycle)."""
    w = pd.Series(np.nan, index=cday.index, dtype=object)
    w[cday.notna()] = WINDOWS[3]
    w[cday.between(4, 8)] = WINDOWS[2]
    w[to_next.between(1, 7) & (cday > 8)] = WINDOWS[0]
    w[cday.between(1, 3)] = WINDOWS[1]
    return w


def cycle_frame(dates: pd.Series, starts: list) -> pd.DataFrame:
    """cycle id, cycle day and days to the next start for each date, from a list of period-start dates."""
    starts = sorted(pd.to_datetime(starts))
    cid = np.full(len(dates), -1); cday = np.full(len(dates), np.nan); to_next = np.full(len(dates), np.nan)
    dv = pd.to_datetime(dates).values
    for i, s in enumerate(starts):
        nxt = starts[i + 1] if i + 1 < len(starts) else None
        m = (dv >= np.datetime64(s)) & ((dv < np.datetime64(nxt)) if nxt is not None else True)
        cid[m] = i
        cday[m] = (dv[m] - np.datetime64(s)) / np.timedelta64(1, "D") + 1
        if nxt is not None:
            to_next[m] = (np.datetime64(nxt) - dv[m]) / np.timedelta64(1, "D")
    return pd.DataFrame({"cycle": cid, "cday": cday, "to_next": to_next}, index=dates.index)


def _stat(z, w):
    ok = ~np.isnan(z)
    z, w = z[ok], w[ok]
    best, which, diffs = -np.inf, None, {}
    for name in WINDOWS:
        inn = w == name
        if inn.sum() >= 3 and (~inn).sum() >= 3:
            diffs[name] = float(z[inn].mean() - z[~inn].mean())
            if diffs[name] > best:
                best, which = diffs[name], name
    return best, which, diffs


def personal_pattern(score: pd.Series, cyc: pd.DataFrame, n_perm: int = 1000, seed: int = 7) -> dict:
    """score: higher = worse day (NaN = no check-in); cyc: output of cycle_frame (same index)."""
    df = pd.DataFrame({"s": score, "cycle": cyc["cycle"], "w": windows(cyc["cday"], cyc["to_next"])})
    df = df[(df["cycle"] >= 0) & df["s"].notna() & df["w"].notna()]
    complete = cyc.loc[cyc["to_next"].notna(), "cycle"].unique()
    per = df[df["cycle"].isin(complete)].groupby("cycle").size()
    n_ok = int((per >= MIN_DAYS_PER_CYCLE).sum())
    if n_ok < MIN_CYCLES:
        return {"available": False, "waiting_for": f"{MIN_CYCLES} completed cycles with {MIN_DAYS_PER_CYCLE}+ check-ins each (has {n_ok})"}
    df = df[df["cycle"].isin(per[per >= MIN_DAYS_PER_CYCLE].index) | ~df["cycle"].isin(complete)]
    sd = df["s"].std()
    if not sd or sd == 0:
        return {"available": False, "waiting_for": "check-ins that vary from day to day"}
    z = ((df["s"] - df["s"].mean()) / sd).values.astype(float)
    w = df["w"].values
    obs, which, diffs = _stat(z, w)
    # null: circular shift of her rated days against her cycle windows (all shifts of 5+ rated days)
    # (tested alternative: also leaving out shifts near a multiple of her cycle length -> more false alarms, 5.0-6.4%
    #  in phase 17b, and no clear power gain, so not used)
    rng = np.random.default_rng(seed)
    n = len(z); lo = min(5, n - 1)
    ge = sum(_stat(np.roll(z, int(rng.integers(lo, n - lo + 1))), w)[0] >= obs for _ in range(n_perm))
    p = (ge + 1) / (n_perm + 1)
    found = bool(p < ALPHA and obs >= MIN_EFFECT_SD)
    return {"available": True, "pattern_found": found, "hardest_window": which if found else None,
            "difference_sd": round(obs, 2), "p": round(p, 3), "cycles_used": n_ok, "rated_days": int(len(df)),
            "by_window_sd": {k: round(v, 2) for k, v in diffs.items()},
            "note": ("Your check-ins have been harder in " + which + " (" + f"{obs:+.2f}" + " SD vs your other days).")
                    if found else "No reliable cycle pattern in your check-ins so far. Many women have none."}
