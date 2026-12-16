"""Phase 19: patterns in our real datasets, as settings for the synthetic data generator (Plan B).

For every daily signal and the daily rating ('badness', higher = worse) in PMData, LifeSnaps, OpenMHC (hourly table),
IFH Affect and fem-state, per person (20+ values), then summarised across people:
  level            median of person means
  between_sd       SD of person means (how much people differ)
  within_sd        median of person SDs (how much one person varies day to day)
  icc              between^2 / (between^2 + within^2)
  lag1, lag7       median within-person autocorrelation at 1 and 7 days (true calendar days)
  weekend_sd       median (weekend mean - weekday mean) / person SD
  missing          median share of days missing between a person's first and last day with any data
Within-person same-day correlations (median over people with 20+ paired days): badness with each signal, rhr-hrv,
sleep-rhr. Check-in behaviour: check-in rate, rate in days 1-30 vs 61-120, share of ratings identical to the previous
rating, P(no check-in tomorrow | today hard vs not), P(watch missing tomorrow | today hard vs not); hard = her 80th pct.
fem-state: period length and cycle length. Aggregates only -> reports/results/phase19_real_patterns*.csv/json
Usage: python scripts/phase19_real_patterns.py
"""
import sys, json, warnings
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
from bw.config import DATA_OUT, RES

warnings.filterwarnings("ignore")
SIG = ["rhr", "hrv", "sleep_min", "sleep_onset_h", "sleep_eff", "steps", "active_min", "sedentary_min", "temp_night", "badness"]


def daily_frames():
    out = {}
    for n in ["pmdata", "lifesnaps", "openmhc_hourly", "ifh"]:
        d = pd.read_parquet(DATA_OUT / f"daily_{n}.parquet")
        parts = []
        for pid, p in d.groupby("person_id"):
            p = p.sort_values("date").drop_duplicates("date").set_index("date")
            have = p[[c for c in SIG if c in p]].notna().any(axis=1)
            if not have.any():
                continue
            rng = pd.date_range(p.index[have.values].min(), p.index[have.values].max(), freq="D")
            p = p.reindex(rng); p["person_id"] = pid; p["weekend"] = (p.index.dayofweek >= 5).astype(float)
            parts.append(p.reset_index(drop=True))
        out[n] = pd.concat(parts, ignore_index=True)
    sys.argv = [sys.argv[0]]
    import phase13_femstate as p13
    f, _ = p13.load()
    f = f.rename(columns={"temp": "temp_night", "mood": "badness", "is_weekend": "weekend"})
    f["person_id"] = f["pid"].astype(str) + "_" + f["ps"].astype(str)
    out["femstate"] = f
    return out


def ac(x, k):
    x = pd.Series(x)
    a, b = x.iloc[k:].values, x.iloc[:-k].values
    m = ~np.isnan(a) & ~np.isnan(b)
    return np.corrcoef(a[m], b[m])[0, 1] if m.sum() >= 15 and np.nanstd(a[m]) > 0 and np.nanstd(b[m]) > 0 else np.nan


def signal_stats(n, d):
    rows = []
    for c in [s for s in SIG if s in d]:
        per = []
        for pid, p in d.groupby("person_id"):
            x = p[c].astype(float)
            if x.notna().sum() < 20 or x.std() == 0:
                continue
            w = p["weekend"] == 1
            per.append({"mean": x.mean(), "sd": x.std(), "lag1": ac(x, 1), "lag7": ac(x, 7),
                        "wk": (x[w].mean() - x[~w].mean()) / x.std() if w.sum() >= 4 and (~w).sum() >= 4 else np.nan,
                        "miss": x.isna().mean()})
        if len(per) < 5:
            continue
        P = pd.DataFrame(per); b, wsd = P["mean"].std(), P["sd"].median()
        rows.append({"dataset": n, "signal": c, "people": len(P), "level": P["mean"].median(), "between_sd": b,
                     "within_sd": wsd, "icc": b ** 2 / (b ** 2 + wsd ** 2), "lag1": P["lag1"].median(),
                     "lag7": P["lag7"].median(), "weekend_sd": P["wk"].median(), "missing": P["miss"].median()})
    return rows


def corr_stats(n, d):
    pairs = [("badness", s) for s in SIG if s != "badness"] + [("rhr", "hrv"), ("sleep_min", "rhr"), ("sleep_min", "steps")]
    rows = []
    for a, b in pairs:
        if a not in d or b not in d:
            continue
        r = []
        for pid, p in d.groupby("person_id"):
            v = p[[a, b]].dropna()
            if len(v) >= 20 and v[a].nunique() > 2 and v[b].nunique() > 2:
                rr = v[a].corr(v[b], method="spearman")
                if np.isfinite(rr):
                    r.append(rr)
        if len(r) >= 5:
            r = np.array(r)
            rows.append({"dataset": n, "pair": f"{a}~{b}", "people": len(r), "median_r": np.median(r),
                         "share_positive": (r > 0).mean()})
    return rows


def behaviour(n, d):
    per = []
    for pid, p in d.groupby("person_id"):
        b = p["badness"].reset_index(drop=True)
        if b.notna().sum() < 20:
            continue
        rated = b.notna()
        first = rated.iloc[:30].mean(); later = rated.iloc[60:120].mean() if len(b) >= 90 else np.nan
        lab = b.dropna(); same = (lab.diff() == 0).iloc[1:].mean()
        hard = (b >= lab.quantile(0.8)) & rated
        nxt_rated = rated.shift(-1); wm = p["rhr"].reset_index(drop=True).isna().shift(-1) if "rhr" in p else None
        ok = nxt_rated.notna()
        per.append({"rate": rated.mean(), "rate_1_30": first, "rate_61_120": later, "same_as_prev": same,
                    "skip_after_hard": 1 - nxt_rated[hard & ok].mean() if (hard & ok).sum() >= 5 else np.nan,
                    "skip_after_other": 1 - nxt_rated[~hard & rated & ok].mean() if (~hard & rated & ok).sum() >= 5 else np.nan,
                    "watch_miss_after_hard": wm[hard & ok].mean() if wm is not None and (hard & ok).sum() >= 5 else np.nan,
                    "watch_miss_after_other": wm[~hard & rated & ok].mean() if wm is not None and (~hard & rated & ok).sum() >= 5 else np.nan})
    P = pd.DataFrame(per)
    return {"dataset": n, "people": len(P), **{k: round(float(P[k].median()), 3) for k in P.columns}}


def femstate_cycle(f):
    lens, per_len = [], []
    for (pid, ps), p in f.groupby(["pid", "ps"]):
        st = p.loc[p["start"] == 1, "t"].values
        lens += list(np.diff(st))
        for s in st:
            run = p[(p.t >= s)]["men"].values
            k = 0
            while k < len(run) and run[k] == 1:
                k += 1
            if 0 < k < 15:
                per_len.append(k)
    lens = np.array(lens); lens = lens[(lens >= 15) & (lens <= 60)]
    return {"cycles": int(len(lens)), "cycle_len_median": float(np.median(lens)), "cycle_len_p5_p95": [float(np.percentile(lens, 5)), float(np.percentile(lens, 95))],
            "period_len_median": float(np.median(per_len)), "period_len_p5_p95": [float(np.percentile(per_len, 5)), float(np.percentile(per_len, 95))], "periods": len(per_len)}


if __name__ == "__main__":
    F = daily_frames()
    S, C, B = [], [], []
    for n, d in F.items():
        S += signal_stats(n, d); C += corr_stats(n, d); B.append(behaviour(n, d))
    S, C, B = pd.DataFrame(S).round(3), pd.DataFrame(C).round(3), pd.DataFrame(B)
    S.to_csv(RES / "phase19_real_patterns_signals.csv", index=False); C.to_csv(RES / "phase19_real_patterns_corr.csv", index=False)
    B.to_csv(RES / "phase19_real_patterns_behaviour.csv", index=False)
    cyc = femstate_cycle(F["femstate"])
    (RES / "phase19_real_patterns_cycle.json").write_text(json.dumps(cyc, indent=1))
    pd.set_option("display.width", 250)
    print(S.to_string(index=False)); print(C.to_string(index=False)); print(B.to_string(index=False)); print(cyc)
