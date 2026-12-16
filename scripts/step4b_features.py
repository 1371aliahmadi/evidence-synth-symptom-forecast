"""Step 4b, stage 1: daily features + labels for synthetic v1.6 (fixed and randomised). SYNTHETIC data.
Reuses bw/model/features.py daily_features (the v1.5 features, unchanged) and adds the v1.6 signals:
  check-in: restless_impulsive, sensory_overload (z vs her previous 28 days)
  watch:    sleep_latency_min, wakeups, resp_rate, walking_hr, stand_time, noise_dba (z, yesterday's z, 3-day mean z)
  app:      reminder_response_min (log, z)
  person:   male, check-in format (coarse / single), no cycle
Labels (never features): y_t1 = hard_rated tomorrow; y_any3 = any hard_rated day in +1..+3 (at least 2 rated);
  y_true_t1 = hidden-state hard day tomorrow (secondary); illness = hidden illness flag today (Q2).
Feature sets (docs/STEP4B_PLAN.md): full_v16, full_v15 (without the new signals), watch, checkin.
Usage: python scripts/step4b_features.py fixed | random       (resumable in chunks of 300 people)
       python scripts/step4b_features.py v1_7_fixed | v1_7_random   (10 Dec: same features on synthetic v1.7)
Output: data/synthetic/v1_6_<mode>/features_4b.parquet, reports/results/step4b_feature_sets.json
"""
import sys, json, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from bw.model.features import daily_features, feature_sets, _past_stats, WATCH, DAILY_FEATURES

MODE = sys.argv[1] if len(sys.argv) > 1 else "fixed"
SRC = ROOT / "data" / "synthetic" / (MODE if MODE.startswith("v1_") else f"v1_6_{MODE}")   # v1_7_fixed etc. allowed
PARTS = SRC / "features_4b_parts"; PARTS.mkdir(exist_ok=True)
NEW_CHECKIN = ["restless_impulsive", "sensory_overload"]
NEW_WATCH = ["sleep_latency_min", "wakeups", "resp_rate", "walking_hr", "stand_time", "noise_dba"]
POINTS = list(range(60, 180, 15))          # the 8 scored days per person, as in v1.5


def extra(P, D):
    P = P.set_index("person_id"); rows = []
    for pid, g in D.groupby("person_id", sort=False):
        g = g.sort_values("day").reset_index(drop=True); p = P.loc[pid]
        f = pd.DataFrame({"person_id": pid, "day": g.day})
        for c in NEW_CHECKIN:
            m, s = _past_stats(g[c].astype(float)); f[f"{c}_z"] = (g[c] - m) / s.replace(0, np.nan)
        for c in NEW_WATCH:
            x = g[c].astype(float); m, s = _past_stats(x); z = (x - m) / s.replace(0, np.nan)
            f[f"{c}_z"] = z; f[f"{c}_z_lag1"] = z.shift(1); f[f"{c}_z_mean3"] = z.rolling(3, min_periods=1).mean()
        r = np.log1p(g["reminder_response_min"].astype(float)); m, s = _past_stats(r)
        f["reminder_log_z"] = (r - m) / s.replace(0, np.nan)
        f["male"] = float(p.sex == "male"); f["no_cycle"] = float(p.cycle_status == "none")
        f["fmt_coarse"] = float(p.checkin_format == "coarse"); f["fmt_single"] = float(p.checkin_format == "single")
        rows.append(f)
    return pd.concat(rows, ignore_index=True)


def labels(R):
    R = R.sort_values(["person_id", "day"]); g = R.groupby("person_id")["hard_rated"]
    nxt = pd.concat([g.shift(-k) for k in (1, 2, 3)], axis=1)
    return pd.DataFrame({"person_id": R.person_id, "day": R.day, "y_t1": g.shift(-1),
                         "y_any3": nxt.max(axis=1).where(nxt.notna().sum(axis=1) >= 2),
                         "y_true_t1": R.groupby("person_id")["hard_true"].shift(-1), "illness": R.illness})


if __name__ == "__main__":
    t0 = time.time()
    P = pd.read_parquet(SRC / "persons.parquet"); D = pd.read_parquet(SRC / "daily.parquet"); R = pd.read_parquet(SRC / "truth.parquet")
    ids = list(P.person_id)
    for k in range(0, len(ids), 300):
        f = PARTS / f"part_{k:05d}.parquet"
        if f.exists():
            continue
        chunk = ids[k:k + 300]; p = P[P.person_id.isin(chunk)]; d = D[D.person_id.isin(chunk)]
        F = daily_features(p, d).merge(extra(p, d), on=["person_id", "day"])
        F.to_parquet(f, index=False); print(MODE, k, F.shape, round(time.time() - t0), "s", flush=True)
    F = pd.concat([pd.read_parquet(f) for f in sorted(PARTS.glob("part_*.parquet"))], ignore_index=True)
    F = F.merge(labels(R), on=["person_id", "day"]); F["is_point"] = F.day.isin(POINTS)
    F.to_parquet(SRC / "features_4b.parquet", index=False)
    v15 = feature_sets(F)["full"]
    new = [c for c in F.columns if any(c.startswith(n) for n in NEW_CHECKIN + NEW_WATCH) or c in
           ("reminder_log_z", "male", "no_cycle", "fmt_coarse", "fmt_single")]
    watch_cols = [c for c in v15 if any(c.startswith(w + "_z") for w in WATCH)] + ["worn"] + \
                 [c for c in new if any(c.startswith(w) for w in NEW_WATCH)]
    # tom_window_profile_z is her average RATING in tomorrow's cycle window, so it belongs to check-in, not to watch/context
    context = [c for c in v15 if c.startswith(("cyc_", "tom_")) and c != "tom_window_profile_z"] + ["adhd", "medicated", "stimulant", "hormonal", "asrs18", "wurs", "age",
                                                                      "male", "no_cycle"]
    checkin_cols = [c for c in v15 if c not in watch_cols and c not in context and c != "tom_window_profile_z"] + \
                   [c for c in new if any(c.startswith(n) for n in NEW_CHECKIN)] + ["reminder_log_z", "fmt_coarse", "fmt_single", "tom_window_profile_z"]
    sets = {"full_v16": v15 + new, "full_v15": v15, "watch": watch_cols + context, "checkin": checkin_cols + context}
    leak = {"y_t1", "y_any3", "y_true_t1", "illness", "hard_rated", "hard_true", "is_point"}
    assert not any(leak & set(v) for v in sets.values()), "label leak"
    (ROOT / "reports" / "results" / "step4b_feature_sets.json").write_text(json.dumps(sets, indent=1))
    print("done", MODE, F.shape, {k: len(v) for k, v in sets.items()}, round(time.time() - t0), "s")
