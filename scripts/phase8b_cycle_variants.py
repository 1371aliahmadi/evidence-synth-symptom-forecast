"""Phase 8b (v1.3): four ways to handle the cycle, compared on the same data.

  A cycle-blind          : wearable z-scores against a rolling 28-day baseline
  B phase as a feature   : A + cycle-phase indicators (perimenstrual, luteal) as model inputs
  C phase-specific base. : wearable z-scores against the person's own follicular / luteal baseline
  D both                 : C + phase indicators
Metrics: per-person AUROC (median), and false alarms per week on luteal vs follicular days at a fixed alert rate.

The real test needs data with wearables + daily ratings + cycle days in the same people (mcPHASES; pending).
Until then the script runs on SIMULATED women (cycle lengths from the Creighton data, perimenstrual risk ratio
3.72 measured in the cpass PMDD data, luteal resting-HR shift 0.5 SD), so the numbers below show how the
comparison works, not a finding. To run on real data, provide a daily table with columns:
person_id, date, rhr (and/or other signals), badness, cycle_day (1 = first day of menses), cycle_length.
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from bw.config import RES, RANDOM_SEED
from bw.loaders import load_cycles

rng = np.random.default_rng(RANDOM_SEED)


def simulate(n_women=200, days=240, rr=3.72, shift=0.5, signal=0.5, base_risk=0.15):
    L = pd.to_numeric(load_cycles()["cycle_length"], errors="coerce").dropna()
    L = L[(L >= 21) & (L <= 45)].values
    rows = []
    for w in range(n_women):
        mean_len = rng.choice(L); t = 0
        while t < days:
            cl = int(np.clip(round(rng.normal(mean_len, 2.2)), 21, 45))
            for k in range(cl):
                if t + k >= days: break
                luteal = k >= cl - 14; peri = (k < 3) or (k >= cl - 3)
                rows.append({"person_id": f"sim{w}", "day": t + k, "cycle_day": k + 1, "cycle_length": cl,
                             "luteal": int(luteal), "peri": int(peri)})
            t += cl
    d = pd.DataFrame(rows)
    p = np.where(d.peri == 1, np.minimum(base_risk * rr, 0.95), base_risk)
    d["hard"] = (rng.random(len(d)) < p).astype(int)
    d["badness"] = d["hard"] + rng.normal(0, 0.5, len(d))
    # physiology measured the evening before: signal for tomorrow's hard day + luteal shift + noise
    nxt_hard = d.groupby("person_id")["hard"].shift(-1).fillna(0)
    d["rhr"] = rng.normal(0, 1, len(d)) + shift * d["luteal"] + signal * nxt_hard
    return d


def features(d):
    d = d.sort_values(["person_id", "day"]).copy(); g = d.groupby("person_id")["rhr"]
    mu = g.transform(lambda s: s.shift(1).rolling(28, min_periods=7).mean())
    sd = g.transform(lambda s: s.shift(1).rolling(28, min_periods=7).std())
    d["z_blind"] = (d.rhr - mu) / sd
    d["z_phase"] = np.nan
    for ph in (0, 1):
        m = d.rhr.where(d.luteal == ph)
        gm = m.groupby(d.person_id)
        mu = gm.transform(lambda s: s.shift(1).rolling(56, min_periods=7).mean().ffill())
        sd = gm.transform(lambda s: s.shift(1).rolling(56, min_periods=7).std().ffill())
        d.loc[d.luteal == ph, "z_phase"] = ((d.rhr - mu) / sd)[d.luteal == ph]
    # next-day phase is known from the cycle log / estimate
    d["peri_next"] = d.groupby("person_id")["peri"].shift(-1)
    d["luteal_next"] = d.groupby("person_id")["luteal"].shift(-1)
    d["y"] = d.groupby("person_id")["hard"].shift(-1)
    return d.dropna(subset=["y", "z_blind", "z_phase", "peri_next"])


VARIANTS = {"A cycle-blind": ["z_blind"], "B phase as a feature": ["z_blind", "peri_next", "luteal_next"],
            "C phase-specific baseline": ["z_phase"], "D both": ["z_phase", "peri_next", "luteal_next"]}


def compare(d, alert_rate=1 / 7):
    d = d.sort_values(["person_id", "day"])
    d["rank"] = d.groupby("person_id").cumcount() / d.groupby("person_id")["day"].transform("size")
    tr, te = d[d["rank"] < 0.6], d[d["rank"] >= 0.6]
    out = []
    for name, f in VARIANTS.items():
        m = LogisticRegression().fit(tr[f], tr.y)
        p = m.predict_proba(te[f])[:, 1]; thr = np.quantile(m.predict_proba(tr[f])[:, 1], 1 - alert_rate)
        pp = [roc_auc_score(v.y, v.p) for _, v in pd.DataFrame({"y": te.y.values, "p": p, "g": te.person_id.values}).groupby("g") if v.y.nunique() == 2]
        a = p >= thr; fa = a & (te.y.values == 0)
        lut = te.luteal_next.values == 1
        out.append({"variant": name, "per_person_auroc_median": round(float(np.median(pp)), 3),
                    "pooled_auroc": round(roc_auc_score(te.y, p), 3),
                    "false_alarms_per_week_luteal": round(7 * fa[lut].sum() / lut.sum(), 3),
                    "false_alarms_per_week_follicular": round(7 * fa[~lut].sum() / (~lut).sum(), 3),
                    "precision": round(float(te.y.values[a].mean()), 3) if a.any() else None})
    return pd.DataFrame(out)


if __name__ == "__main__":
    res = compare(features(simulate()))
    res.insert(0, "data", "SIMULATED (rr 3.72, luteal shift 0.5 SD)")
    res.to_csv(RES / "phase8b_cycle_variants_SIMULATED.csv", index=False)
    print(res.to_string())
