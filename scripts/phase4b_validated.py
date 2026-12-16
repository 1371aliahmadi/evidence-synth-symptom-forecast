"""Phase 4b (v1.1): forecasting with a proper validation set, calibration and walk-forward testing.

Changes from v1 (phase4_forecast.py):
- each person's days in time order: 60% train / 20% validation / 20% test
- model settings chosen on validation (small grid; LightGBM and logistic regression)
- probabilities calibrated on validation (Platt scaling), so "30% risk" means about 30%
- alert threshold chosen on validation: highest precision with at most 1 alert per week
- walk-forward test: train on everything before a time point, predict the next block (as the app would run)
- the exact app feature set (Apple-Watch-available features + check-in) is evaluated and saved as the v1.1 app model
Only aggregate metrics are written.
"""
import sys, json, warnings, itertools
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import lightgbm as lgb
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from bw.config import DATA_OUT, RES, FIG, MODELS, HARD_DAY_QUANTILE, MIN_LABELLED_DAYS, RANDOM_SEED
from bw.features import complete_days, rolling_z, add_lags, WEARABLE
from bw.models import LR, logit, apply_platt

warnings.filterwarnings("ignore")
rng = np.random.default_rng(RANDOM_SEED)
EXTRA = sys.argv[1:]   # optional: extra daily-table names, e.g. openmhc_hourly
APP_FEATS = ["rhr_z", "sleep_min_z", "steps_z", "active_min_z", "rhr_z_m3", "sleep_min_z_m3", "steps_z_m3",
             "active_min_z_m3", "dow", "checkin_z"]


def prepare(name, fr=(0.6, 0.2)):
    df = pd.read_parquet(DATA_OUT / f"daily_{name}.parquet")
    if name.startswith("openmhc"):
        keep = df.groupby("person_id")["badness"].count()
        df = df[df.person_id.isin(keep[keep >= MIN_LABELLED_DAYS].index)]
    df = complete_days(df)
    have = [c for c in WEARABLE if c in df and df[c].notna().any()]
    df = rolling_z(df, have)
    zc = [c + "_z" for c in have if c + "_z" in df]
    df = add_lags(df, zc)
    df["target_bad"] = df.groupby("person_id")["badness"].shift(-1)
    feats = zc + [c + "_m3" for c in zc] + (["onset_sd7"] if "onset_sd7" in df and df["onset_sd7"].notna().any() else []) + ["dow"]
    df = df[df["target_bad"].notna() & df[zc].notna().any(axis=1)].copy()
    parts = []
    for pid, g in df.groupby("person_id"):
        if len(g) < MIN_LABELLED_DAYS:
            continue
        g = g.sort_values("date").copy(); n = len(g)
        a, b = int(n * fr[0]), int(n * (fr[0] + fr[1]))
        g["split"] = ["train"] * a + ["val"] * (b - a) + ["test"] * (n - b)
        g["rel"] = np.arange(n) / n
        tr = g[g.split == "train"]
        thr, med = tr["target_bad"].quantile(HARD_DAY_QUANTILE), tr["target_bad"].median()
        g["y"] = ((g["target_bad"] >= thr) & (g["target_bad"] > med)).astype(int)
        if g.loc[g.split == "train", "y"].nunique() < 2:
            continue
        mu, sd = tr["badness"].mean(), tr["badness"].std(ddof=0) or 1.0
        g["checkin_z"] = (g["badness"] - mu) / sd
        parts.append(g)
    d = pd.concat(parts, ignore_index=True); d["dataset"] = name
    return d, feats


def lgb_model(p):
    return lgb.LGBMClassifier(n_estimators=p["n"], learning_rate=0.04, num_leaves=p["leaves"], min_child_samples=p["mcs"],
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                              random_state=RANDOM_SEED, verbose=-1)




GRID = [("lgb", dict(n=n, leaves=l, mcs=m)) for n, l, m in itertools.product([100, 250], [7, 15], [25, 60])] + \
       [("lr", dict(C=c)) for c in [0.03, 0.3, 3.0]]


def build(kind, p):
    return lgb_model(p) if kind == "lgb" else LR(p["C"])


def platt(p_val, y_val):
    """Returns (a, b): calibrated = sigmoid(a * logit(p) + b). Stored as numbers so the app can apply it."""
    c = LogisticRegression().fit(logit(p_val).reshape(-1, 1), y_val)
    return float(c.coef_[0, 0]), float(c.intercept_[0])





def pick_threshold(p, y, max_rate=1 / 7):
    best = (None, -1)
    for t in np.unique(np.round(p, 4)):
        a = p >= t
        if 0 < a.mean() <= max_rate and a.sum() >= 3:
            prec = y[a].mean()
            if prec > best[1]:
                best = (float(t), float(prec))
    return best[0] if best[0] is not None else float(np.quantile(p, 1 - max_rate))


def auc_ci(y, p, g):
    if len(np.unique(y)) < 2:
        return None, None, None
    df = pd.DataFrame({"y": y, "p": p, "g": g}); grp = {k: (v.y.values, v.p.values) for k, v in df.groupby("g")}
    ids = np.array(list(grp)); boots = []
    for _ in range(300):
        s = rng.choice(ids, len(ids)); yy = np.concatenate([grp[i][0] for i in s]); pp = np.concatenate([grp[i][1] for i in s])
        if len(np.unique(yy)) == 2: boots.append(roc_auc_score(yy, pp))
    per = [roc_auc_score(v.y, v.p) for _, v in df.groupby("g") if v.y.nunique() == 2 and len(v) >= 6]
    return round(roc_auc_score(y, p), 3), [round(np.percentile(boots, 2.5), 3), round(np.percentile(boots, 97.5), 3)], \
        (round(float(np.median(per)), 3) if per else None)


def evaluate(d, feats, label):
    tr, va, te = d[d.split == "train"], d[d.split == "val"], d[d.split == "test"]
    best = None
    for kind, p in GRID:
        m = build(kind, p).fit(tr[feats], tr.y)
        pv = m.predict_proba(va[feats])[:, 1]
        a = roc_auc_score(va.y, pv) if va.y.nunique() == 2 else 0.5
        if best is None or a > best[0]:
            best = (a, kind, p, m, pv)
    a_val, kind, p, m, pv = best
    cal = platt(pv, va.y.values)
    pt = apply_platt(m.predict_proba(te[feats])[:, 1], cal); pvc = apply_platt(pv, cal)
    thr = pick_threshold(pvc, va.y.values)
    al = pt >= thr
    auc, ci, per = auc_ci(te.y.values, pt, te.person_id.values)
    return {"features": label, "chosen": f"{kind} {p}", "val_auroc": round(a_val, 3), "test_auroc": auc, "test_auroc_ci95": ci,
            "per_person_auroc_median": per, "brier": round(brier_score_loss(te.y, pt), 4),
            "brier_baseline": round(brier_score_loss(te.y, np.full(len(te), tr.y.mean())), 4),
            "alerts_per_week": round(float(al.mean() * 7), 2), "alert_precision": round(float(te.y[al].mean()), 3) if al.any() else None,
            "base_rate": round(float(te.y.mean()), 3)}, (kind, p, m, cal, thr)


def walk_forward(d, feats, kind, p):
    preds = []
    for f in [0.5, 0.6, 0.7, 0.8, 0.9]:
        trn, tst = d[d.rel < f], d[(d.rel >= f) & (d.rel < f + 0.1)]
        if trn.y.nunique() < 2 or len(tst) == 0:
            continue
        m = build(kind, p).fit(trn[feats], trn.y)
        preds.append(pd.DataFrame({"y": tst.y.values, "p": m.predict_proba(tst[feats])[:, 1], "g": tst.person_id.values}))
    P = pd.concat(preds)
    auc, ci, per = auc_ci(P.y.values, P.p.values, P.g.values)
    return {"walk_forward_auroc": auc, "walk_forward_ci95": ci, "walk_forward_per_person_median": per}


rows = []; datasets = ["pmdata", "lifesnaps", "openmhc"] + EXTRA; store = {}
for name in datasets:
    d, feats = prepare(name); store[name] = (d, feats)
    for label, fs in [("check-in only", ["checkin_z"]), ("wearable only", feats), ("wearable + check-in", feats + ["checkin_z"])]:
        r, (kind, p, m, cal, thr) = evaluate(d, fs, label)
        r.update(walk_forward(d, fs, kind, p)); r.update({"dataset": name, "persons": int(d.person_id.nunique())})
        rows.append(r); print(name, label, {k: r[k] for k in ["chosen", "test_auroc", "per_person_auroc_median", "walk_forward_auroc", "alert_precision", "alerts_per_week"]})

# exact app feature set, pooled PMData + LifeSnaps -> v1.1 app model (trained on train, calibrated + thresholds on validation)
pool = pd.concat([store["pmdata"][0], store["lifesnaps"][0]], ignore_index=True)
for f in APP_FEATS:
    if f not in pool: pool[f] = np.nan
r, (kind, p, m, cal, thr) = evaluate(pool, APP_FEATS, "APP feature set")
r.update(walk_forward(pool, APP_FEATS, kind, p)); r.update({"dataset": "pmdata+lifesnaps", "persons": int(pool.person_id.nunique())})
rows.append(r); print("APP", r)
pv = apply_platt(m.predict_proba(pool.loc[pool.split == "val", APP_FEATS])[:, 1], cal)
joblib.dump({"model": m, "features": APP_FEATS, "platt_ab": cal, "gate": thr, "alert": float(np.quantile(pv, 0.8)),
             "note": f"v1.1: {kind} {p}, trained on PMData+LifeSnaps train days, calibrated and thresholded on validation days; "
                     f"test AUROC {r['test_auroc']}. Research prototype, not a medical device."},
            MODELS / "app_model_v1_1.joblib")

out = pd.DataFrame(rows)
out.to_csv(RES / "phase4b_validated.csv", index=False)
pd.set_option("display.width", 250)
print(out[["dataset", "features", "chosen", "val_auroc", "test_auroc", "test_auroc_ci95", "per_person_auroc_median", "walk_forward_auroc",
           "brier", "brier_baseline", "alerts_per_week", "alert_precision", "base_rate"]].to_string())
