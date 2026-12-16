"""Phase 17c: how big a personal cycle effect can bw/cycle_pattern.py find, and after how long?
Simulated check-ins: AR(1) stickiness 0.5, 30% missing days, cycle length 26-31 days; an effect of +E SD added on one
window (period days 1-3, or the week before the period); 300 runs per setting. Prints the share detected (app rule).
Usage: python scripts/phase17c_power.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from bw.cycle_pattern import personal_pattern, cycle_frame, windows

rng = np.random.default_rng(5)


def run(E, n, win, N=300, phi=0.5, miss=0.3):
    dates = pd.Series(pd.date_range("2025-01-01", periods=n)); hit = tot = same = 0
    for _ in range(N):
        L = int(rng.integers(26, 32)); s0 = int(rng.integers(0, 10))
        f = cycle_frame(dates, [dates[0] + pd.Timedelta(days=s0 + k * L) for k in range(12) if s0 + k * L < n])
        e = np.zeros(n); e[0] = rng.normal()
        for i in range(1, n):
            e[i] = phi * e[i - 1] + np.sqrt(1 - phi ** 2) * rng.normal()
        e = e + E * (windows(f["cday"], f["to_next"]) == win).values
        s = pd.Series(e); s[rng.random(n) < miss] = np.nan
        r = personal_pattern(s, f, n_perm=300, seed=int(rng.integers(1e9)))
        if r["available"]:
            tot += 1; hit += r["pattern_found"]; same += r["pattern_found"] and r["hardest_window"] == win
    return tot, round(hit / tot, 2), round(same / tot, 2)


print("effect_sd days window -> (runs, detected, detected in the right window)")
for win in ["period days 1-3", "the week before your period"]:
    for n in [90, 180]:
        for E in [0.5, 0.8, 1.0, 1.5]:
            print(E, n, win, run(E, n, win))
