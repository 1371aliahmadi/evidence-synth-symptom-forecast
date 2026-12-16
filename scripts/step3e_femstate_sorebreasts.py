"""Step 3e (v1.7, 10 Dec 2026): sore breasts and cramps in fem-state (REAL data, aggregates only), for the v1.7 generator.

Why: Q13 "Are period symptoms coming?" needs sore breasts in the synthetic data (cramps already exist as the 'pain' item,
from phase 22). Same method as scripts/phase22_close_assumptions.py (cramps): symptom values 1..5 in the file (1 = none),
grouped none (1) / mild (2-3) / strong (4-5), now by four cycle windows: period days 1-3, days 4-8, the 7 days before the
next period, other days. Also the within-person links the generator must reproduce (lag-1 r of each symptom, and
sore breasts -> cramps the next day, as in step 4a's symptom network).
Loader: scripts/phase13_femstate.py load() (the same fem-state loader as phase 13 / 22 / step 4a).
Output: reports/results/step3e_femstate_sorebreasts.json (aggregates only; real data stays on this laptop)
Usage: python scripts/step3e_femstate_sorebreasts.py
"""
import sys, json, warnings
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
from bw.config import RES
warnings.filterwarnings("ignore")

sys.argv = [sys.argv[0]]
import phase13_femstate as p13
f, _ = p13.load()
f = f.sort_values(["ps", "t"]).reset_index(drop=True)

# days to the next observed period start (as in phase 22)
f["to_next"] = np.nan
for ps, g in f.groupby("ps"):
    st = g.loc[g.start == 1, "t"].values
    tn = [(st[st > t_][0] - t_) if (st > t_).any() else np.nan for t_ in g.t.values]
    f.loc[g.index, "to_next"] = tn
win = np.where(f.dsl <= 3, "period_days_1_3", np.where(f.dsl <= 8, "days_4_8",
               np.where(f.to_next <= 7, "week_before", "other")))
f["window"] = win

out = {"note": "fem-state, values 1..5 (1 = none); mild = 2-3, strong = 4-5; windows by days since period start (dsl) and days to the next start",
       "people": int(f.pid.nunique())}
for sym in ["sorebreasts", "cramps"]:
    rows = {}
    for w in ["period_days_1_3", "days_4_8", "week_before", "other"]:
        x = f.loc[(f.window == w) & f[sym].notna(), sym]
        rows[w] = {"n": int(len(x)), "none": round(float((x <= 1).mean()), 3), "mild": round(float(((x > 1) & (x <= 3)).mean()), 3),
                   "strong": round(float((x > 3).mean()), 3)}
    out[sym + "_by_window"] = rows


def within_r(a, b, lag=0, min_days=20):
    """pooled within-person r of a(t) and b(t+lag): each person's values minus her own mean (people with >= min_days pairs)"""
    xs, ys = [], []
    for ps, g in f.groupby("ps"):
        x = g[a].values.astype(float); y = g[b].shift(-lag).values.astype(float)
        ok = ~np.isnan(x) & ~np.isnan(y)
        if ok.sum() >= min_days and np.nanstd(x[ok]) > 0 and np.nanstd(y[ok]) > 0:
            xs.append(x[ok] - x[ok].mean()); ys.append(y[ok] - y[ok].mean())
    x = np.concatenate(xs); y = np.concatenate(ys)
    return {"r_within": round(float(np.corrcoef(x, y)[0, 1]), 3), "people": len(xs), "pairs": int(len(x))}


out["links"] = {"sorebreasts_lag1_autocorr": within_r("sorebreasts", "sorebreasts", 1),
                "cramps_lag1_autocorr": within_r("cramps", "cramps", 1),
                "sorebreasts_cramps_same_day": within_r("sorebreasts", "cramps", 0),
                "sorebreasts_today_cramps_tomorrow": within_r("sorebreasts", "cramps", 1),
                "cramps_today_sorebreasts_tomorrow": within_r("cramps", "sorebreasts", 1)}
out["share_people_ever_sorebreasts_over_1"] = round(float(f.groupby("pid")["sorebreasts"].max().gt(1).mean()), 3)
(RES / "step3e_femstate_sorebreasts.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
