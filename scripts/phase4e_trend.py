"""Phase 4e (v1.4): forecast the next few days' trend instead of a single day.

Idea from Balliu et al. 2024 (npj Digital Medicine 7:49): personalised models predicted the slow trend of
depression severity well, and most of the gain came from modelling each person's own level over time. Single days
are noisy (sleep, events), so a 3- or 7-day outlook may be both more predictable and more useful for planning.

Targets (all relative to the person's previous 28 rated days, past-only baseline, same as phase4d):
  T1 tomorrow; T3 mean of the next 3 days (>= 2 rated); T7 mean of the next 7 days (>= 4 rated)
Models: 'as usual' (0), persistence (mean of the last 7 days, scaled on training data), ridge, gradient boosting.
Evaluation: walk-forward per person (as phase4d), within-person R2 skill vs 'as usual' and vs persistence,
per-person Spearman correlation. Note: targets of neighbouring days overlap, so p-values are optimistic.
Usage: python scripts/phase4e_trend.py <pmdata|lifesnaps|openmhc_hourly|summary>
"""
import sys, json, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[0])); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import lightgbm as lgb
from scipy.stats import wilcoxon, spearmanr
from sklearn.linear_model import Ridge
from bw.config import RES, RANDOM_SEED
from phase4d_v14 import prepare, CUTS

warnings.filterwarnings("ignore")


def add_targets(d):
    out = []
    for pid, p in d.groupby("person_id"):
        z = p["z_roll"]
        f = lambda k, mp: pd.concat([z.shift(-i) for i in range(1, k + 1)], axis=1).pipe(
            lambda m: m.mean(axis=1).where(m.notna().sum(axis=1) >= mp))
        p = p.copy(); p["T1"] = z.shift(-1); p["T3"] = f(3, 2); p["T7"] = f(7, 4)
        p["past7"] = z.rolling(7, min_periods=3).mean()
        out.append(p)
    return pd.concat(out)


def run(name):
    d, wfeat, betw, miss = prepare(name)
    d = add_targets(d)
    feats = wfeat + betw + miss + ["checkin_z", "past7", "dow"]
    rows = []
    for T in ["T1", "T3", "T7"]:
        u = d[d[T].notna() & d["checkin_z"].notna()].copy()
        u["pos"] = u.groupby("person_id").cumcount() / u.groupby("person_id")[T].transform("count")
        tes = []
        for k in range(len(CUTS) - 1):
            tr = u[u.pos < CUTS[k]]; te = u[(u.pos >= CUTS[k]) & (u.pos < CUTS[k + 1])].copy()
            if len(te) == 0 or len(tr) < 50:
                continue
            mu = tr[feats].astype(float).mean(); sd = tr[feats].astype(float).std().replace(0, 1).fillna(1)
            Z = lambda df: ((df[feats].astype(float) - mu) / sd).fillna(0.0).values
            b = np.polyfit(tr["past7"].fillna(0), tr[T], 1)                  # persistence, scaled
            te["p_usual"] = 0.0
            te["p_persist"] = np.polyval(b, te["past7"].fillna(0))
            te["p_ridge"] = Ridge(alpha=10.0).fit(Z(tr), tr[T]).predict(Z(te))
            te["p_gboost"] = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.04, num_leaves=7, min_child_samples=40,
                                               subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                               random_state=RANDOM_SEED, verbose=-1).fit(tr[feats].astype(float), tr[T]).predict(te[feats].astype(float))
            tes.append(te)
        te = pd.concat(tes)
        for m in ["persist", "ridge", "gboost"]:
            num = den = denp = 0.0; dif, rho = [], []
            for _, v in te.groupby("person_id"):
                if len(v) < 10:
                    continue
                sm = ((v[f"p_{m}"] - v[T]) ** 2).sum(); su = (v[T] ** 2).sum(); sp = ((v["p_persist"] - v[T]) ** 2).sum()
                num += sm; den += su; denp += sp; dif.append((su - sm) / len(v))
                if v[f"p_{m}"].nunique() > 1 and v[T].nunique() > 1:
                    rho.append(spearmanr(v[T], v[f"p_{m}"]).correlation)
            dif = np.array(dif)
            rows.append({"dataset": name, "target": T, "model": m, "persons": int(len(dif)), "test_days": int(len(te)),
                         "r2_skill_vs_usual": round(1 - num / den, 3),
                         "r2_skill_vs_persistence": round(1 - num / denp, 3) if m != "persist" else 0.0,
                         "share_persons_better_than_usual": round(float((dif > 0).mean()), 3),
                         "wilcoxon_p": round(float(wilcoxon(dif).pvalue), 4) if len(dif) >= 6 else None,
                         "pp_spearman_median": round(float(np.nanmedian(rho)), 3) if rho else None})
    (RES / f"phase4e_trend_{name}.json").write_text(json.dumps(rows, indent=1))
    print(pd.DataFrame(rows).to_string())


def summary():
    rows = []
    for n in ["pmdata", "lifesnaps", "openmhc_hourly"]:
        f = RES / f"phase4e_trend_{n}.json"
        if f.exists():
            rows += json.loads(f.read_text())
    S = pd.DataFrame(rows); S.to_csv(RES / "phase4e_trend_summary.csv", index=False)
    print(S.to_string())


if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else "summary"
    summary() if a == "summary" else run(a)
