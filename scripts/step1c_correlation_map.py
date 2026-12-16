"""Step 1c: correlation map — which daily symptom labels move together with which watch signals, WITHIN each person.

For every dataset, label (self-report) and signal (wearable), on the same day and signal today -> label tomorrow:
  r_within = repeated-measures correlation: both series centred on each person's own mean, then pooled
             (sum of within-person cross-products / sqrt of within-person sums of squares).
  95% CI    = bootstrap over people (500 resamples of the per-person sums).
  p         = from r with df = days - people - 1; q = Benjamini-Hochberg over all tests in the run.
People need >= MIN_DAYS paired days to count. Real data stays here; only these aggregate numbers are written.

Derived signals (our choices, computed per person on a complete day grid):
  sleep_sd7  = SD of sleep minutes over the last 7 nights (>= 4 nights)   [sleep regularity, Denyer et al. 2025]
  onset_sd7  = SD of sleep onset hour over the last 7 nights (>= 4 nights)
  onset_dev  = |sleep onset - her own median onset| (hours)
Datasets: pmdata, lifesnaps, ifh, openmhc_hourly, relax (data/interim), fem-state (phase 13 loader),
          hrv_diary (Sci Data 2025 wearable HRV + sleep diary, CC BY 4.0; ../datasets/hrv_sleeü_diary).
Usage: python scripts/step1c_correlation_map.py <dataset|combine>      (each dataset stage < 3 min)
"""
import sys, json, glob
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np, pandas as pd
from scipy import stats
from bw.config import DATA_OUT, RES, DATASETS

MIN_DAYS = 14
NBOOT = 500
RNG = np.random.default_rng(20261208)
CACHE = RES / "step1c_parts"; CACHE.mkdir(parents=True, exist_ok=True)
SIGNALS = ["rhr", "hrv", "sleep_min", "sleep_onset_h", "sleep_eff", "steps", "active_min", "sedentary_min",
           "temp_night", "hr_night", "lab_watch_walkingheartrateaverage", "lab_watch_respiratoryrate",
           "lab_watch_standtime", "fitbit_stress", "light_day", "hr_day", "rmssd_night", "hr_night_diary",
           "sleep_sd7", "onset_sd7", "onset_dev"]


def complete_grid(d, key="person_id", date="date"):
    out = []
    for pid, g in d.groupby(key, sort=False):
        g = g.drop_duplicates(date, keep="last").set_index(date).sort_index()
        g = g.reindex(pd.date_range(g.index.min(), g.index.max(), freq="D")); g.index.name = date
        g[key] = pid; out.append(g.reset_index())
    return pd.concat(out, ignore_index=True)


def derive(d):
    g = d.groupby("person_id", sort=False)
    if "sleep_min" in d:
        d["sleep_sd7"] = g["sleep_min"].transform(lambda s: s.rolling(7, min_periods=4).std())
    if "sleep_onset_h" in d and d["sleep_onset_h"].notna().any():
        d["onset_sd7"] = g["sleep_onset_h"].transform(lambda s: s.rolling(7, min_periods=4).std())
        d["onset_dev"] = (d["sleep_onset_h"] - g["sleep_onset_h"].transform("median")).abs()
    return d


def rm_corr(d, x, y):
    """repeated-measures correlation with person bootstrap; d has person_id, x, y"""
    s = d[["person_id", x, y]].dropna()
    cnt = s.groupby("person_id").size(); s = s[s.person_id.isin(cnt[cnt >= MIN_DAYS].index)]
    if s.person_id.nunique() < 5:
        return None
    s = s.assign(xc=s[x] - s.groupby("person_id")[x].transform("mean"), yc=s[y] - s.groupby("person_id")[y].transform("mean"))
    per = s.groupby("person_id").apply(lambda g: pd.Series({"sxy": (g.xc * g.yc).sum(), "sxx": (g.xc ** 2).sum(),
                                                            "syy": (g.yc ** 2).sum(), "n": len(g)}), include_groups=False)
    per = per[(per.sxx > 0) & (per.syy > 0)]
    P = len(per)
    if P < 5:
        return None
    r = per.sxy.sum() / np.sqrt(per.sxx.sum() * per.syy.sum())
    N = int(per.n.sum()); df = N - P - 1
    t = r * np.sqrt(df / max(1e-12, 1 - r ** 2)); p = 2 * stats.t.sf(abs(t), df)
    A = per[["sxy", "sxx", "syy"]].to_numpy()
    idx = RNG.integers(0, P, size=(NBOOT, P)); B = A[idx].sum(axis=1)
    rb = B[:, 0] / np.sqrt(B[:, 1] * B[:, 2])
    return {"n_people": P, "n_days": N, "r_within": round(float(r), 4), "ci_low": round(float(np.percentile(rb, 2.5)), 4),
            "ci_high": round(float(np.percentile(rb, 97.5)), 4), "p": float(p),
            "median_person_r": round(float(np.median(per.sxy / np.sqrt(per.sxx * per.syy))), 4)}


def run(name, d, labels):
    d = d.sort_values(["person_id", "date"]).reset_index(drop=True)
    sig = [c for c in SIGNALS if c in d and d[c].notna().sum() > 0]
    rows = []
    for lab in labels:
        d[lab + "__next"] = d.groupby("person_id")[lab].shift(-1)          # rows are a complete day grid
        for s in sig:
            for lag, y in [("same_day", lab), ("next_day", lab + "__next")]:
                res = rm_corr(d, s, y)
                if res:
                    rows.append({"dataset": name, "label": lab, "signal": s, "lag": lag, **res})
    out = pd.DataFrame(rows)
    out.to_csv(CACHE / f"{name}.csv", index=False)
    cov = {"dataset": name, "people": int(d.person_id.nunique()), "labels": labels, "signals": sig, "tests": len(out)}
    (CACHE / f"{name}_coverage.json").write_text(json.dumps(cov, indent=1))
    print(json.dumps(cov))


def built(name, labels=None):
    d = pd.read_parquet(DATA_OUT / f"daily_{name}.parquet")
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    d = derive(complete_grid(d))
    labels = labels or [c for c in d.columns if c.startswith("lab_") and not c.startswith("lab_watch_")] + ["badness"]
    return d, [l for l in labels if l in d and d[l].notna().sum() > 0]


def femstate():
    sys.argv = [sys.argv[0], "all", "fresh"]
    import phase13_femstate as p13
    d, _ = p13.load()
    d = d.rename(columns={"ps": "person_id", "temp": "temp_night"})
    d["date"] = pd.Timestamp("2000-01-01") + pd.to_timedelta(d["t"] - d.groupby("person_id")["t"].transform("min"), unit="D")
    d = derive(d)
    return d, p13.SYM + ["mood"]


def hrv_diary():
    root = Path(glob.glob(str(DATASETS / "hrv_slee*_diary"))[0])
    s = pd.read_csv(root / "sensor_hrv_filtered.csv", usecols=["deviceId", "ts_start", "HR", "rmssd", "steps", "light_avg"])
    s["t"] = pd.to_datetime(s.ts_start, unit="ms")
    # local time offset estimated from the data: brightest hour of the day = 13:00 local (our assumption)
    hourly_light = s.groupby(s.t.dt.hour)["light_avg"].median()
    off = int((13 - int(hourly_light.idxmax())) % 24)
    s["ltime"] = s.t + pd.Timedelta(hours=off)
    s["date"] = s["ltime"].dt.normalize(); h = s["ltime"].dt.hour
    night = s[h < 6].groupby(["deviceId", "date"]).agg(rmssd_night=("rmssd", "mean"), hr_night_diary=("HR", "mean"))
    day = s[(h >= 8) & (h < 20)].groupby(["deviceId", "date"]).agg(light_day=("light_avg", "mean"), hr_day=("HR", "mean"),
                                                                    steps=("steps", "sum"))
    day.index = day.index.set_levels(day.index.levels[1] + pd.Timedelta(days=1), level=1)   # the day BEFORE the night
    w = night.join(day, how="outer").reset_index().rename(columns={"deviceId": "person_id"})
    q = pd.read_csv(root / "sleep_diary.csv").rename(columns={"userId": "person_id", "wakeup@night": "wakeups_night"})
    q["date"] = pd.to_datetime(q["date"])        # assumption: diary date = the morning she woke up
    labs = ["sleep_latency", "waso", "sleep_efficiency", "wakeups_night", "sleep_duration"]
    q = q[["person_id", "date"] + labs].rename(columns={c: "diary_" + c for c in labs})
    d = complete_grid(w.merge(q, on=["person_id", "date"], how="outer"))
    print("estimated local offset (h):", off)
    return d, ["diary_" + c for c in labs]


def combine():
    parts = [pd.read_csv(f) for f in sorted(CACHE.glob("*.csv"))]
    A = pd.concat(parts, ignore_index=True)
    p = A.p.to_numpy(); o = np.argsort(p); m = len(p)
    q = np.empty(m); q[o] = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    A["q"] = np.minimum(q, 1.0).round(5); A["p"] = A.p.round(6)
    A = A.sort_values(["dataset", "label", "lag", "q"])
    A.to_csv(RES / "step1c_correlation_map.csv", index=False)
    cov = [json.loads(Path(f).read_text()) for f in sorted(CACHE.glob("*_coverage.json"))]
    top = A[(A.q < 0.05)].assign(abs_r=lambda x: x.r_within.abs()).sort_values("abs_r", ascending=False)
    summary = {"tests": int(m), "significant_q05": int((A.q < 0.05).sum()), "min_days_per_person": MIN_DAYS,
               "coverage": cov,
               "top30": top.head(30)[["dataset", "label", "signal", "lag", "r_within", "ci_low", "ci_high", "n_people", "q"]].to_dict("records")}
    (RES / "step1c_correlation_map_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ["tests", "significant_q05"]}))


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "combine":
        combine()
    elif what == "femstate":
        run("femstate", *femstate())
    elif what == "hrv_diary":
        run("hrv_diary", *hrv_diary())
    else:
        run(what, *built(what))
