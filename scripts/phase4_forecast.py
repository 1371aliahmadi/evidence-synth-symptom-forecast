"""Phase 4: forecast tomorrow's hard day.

Design (sources in README):
- target: tomorrow is in the person's worst 20% of days (threshold from that person's training days only)
- features: within-person z-scores of wearable signals (today and 3-day mean), sleep-onset variability,
  weekday, and optionally today's own check-in
- split: time-ordered per person (first 70% train, last 30% test) -> no future leakage
- models: check-in only (logistic), global LightGBM (wearable / wearable+check-in), personal logistic per person
  (personal vs generic comparison as in Jaques et al. 2017)
- transfer: leave-one-dataset-out on shared features
Only aggregate metrics are written.
"""
import sys, json, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bw.config import DATA_OUT, RES, FIG, MODELS, HARD_DAY_QUANTILE, TRAIN_FRACTION, MIN_LABELLED_DAYS, RANDOM_SEED
from bw.features import complete_days, rolling_z, add_lags, WEARABLE

warnings.filterwarnings("ignore")
HORIZON = int(sys.argv[1]) if len(sys.argv) > 1 else 1   # 1 = forecast tomorrow, 0 = same-day association
SUF = "" if HORIZON == 1 else f"_h{HORIZON}"
rng = np.random.default_rng(RANDOM_SEED)
LGB = dict(n_estimators=250, learning_rate=0.04, num_leaves=15, min_child_samples=25, subsample=0.8,
           subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=RANDOM_SEED, verbose=-1)


def prepare(name):
    df = pd.read_parquet(DATA_OUT / f"daily_{name}.parquet")
    if name == "openmhc":  # only people with enough happiness ratings matter for forecasting
        keep = df.groupby("person_id")["badness"].count()
        df = df[df.person_id.isin(keep[keep >= MIN_LABELLED_DAYS].index)]
    df = complete_days(df)
    have = [c for c in WEARABLE if c in df and df[c].notna().any()]
    df = rolling_z(df, have)
    zc = [c + "_z" for c in have if c + "_z" in df]
    df = add_lags(df, zc)
    df["target_bad"] = df.groupby("person_id")["badness"].shift(-HORIZON)
    feats = zc + [c + "_m3" for c in zc] + (["onset_sd7"] if "onset_sd7" in df else []) + ["dow"]
    df = df[df["target_bad"].notna() & df[zc].notna().any(axis=1)].copy()
    parts = []
    for pid, g in df.groupby("person_id"):
        if len(g) < MIN_LABELLED_DAYS:
            continue
        g = g.sort_values("date").copy()
        ntr = int(len(g) * TRAIN_FRACTION)
        g["split"] = ["train"] * ntr + ["test"] * (len(g) - ntr)
        tr = g[g.split == "train"]
        thr = tr["target_bad"].quantile(HARD_DAY_QUANTILE)
        med = tr["target_bad"].median()
        # hard day = in the person's worst 20% AND worse than their usual day (handles ties on 0-10 / count scales)
        g["y"] = ((g["target_bad"] >= thr) & (g["target_bad"] > med)).astype(int)
        if g.loc[g.split == "train", "y"].nunique() < 2:
            continue
        mu, sd = tr["badness"].mean(), tr["badness"].std(ddof=0) or 1.0
        g["checkin_z"] = (g["badness"] - mu) / sd   # today's own check-in, scaled with training days only
        parts.append(g)
    d = pd.concat(parts, ignore_index=True)
    d["dataset"] = name
    return d, feats


def metrics(y, p, persons):
    out = {"n_days": int(len(y)), "base_rate": round(float(np.mean(y)), 3)}
    if len(np.unique(y)) < 2:
        return out
    out["auroc"] = round(float(roc_auc_score(y, p)), 3)
    out["pr_auc"] = round(float(average_precision_score(y, p)), 3)
    # person-level bootstrap CI for AUROC
    df = pd.DataFrame({"y": y, "p": p, "g": persons})
    grp = {k: (g.y.values, g.p.values) for k, g in df.groupby("g")}
    ids = np.array(list(grp)); boots = []
    for _ in range(200):
        s = rng.choice(ids, len(ids), replace=True)
        yy = np.concatenate([grp[i][0] for i in s]); pp = np.concatenate([grp[i][1] for i in s])
        if len(np.unique(yy)) == 2:
            boots.append(roc_auc_score(yy, pp))
    if boots:
        out["auroc_ci95"] = [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)]
    per = [roc_auc_score(g.y, g.p) for _, g in df.groupby("g") if g.y.nunique() == 2 and len(g) >= 8]
    if per:
        out["per_person_auroc_median"] = round(float(np.median(per)), 3)
        out["persons_scored"] = len(per)
    return out


def alert_stats(y, p, thr, days_per_week=7):
    a = p >= thr
    if a.sum() == 0:
        return {"alerts_per_week": 0.0, "precision": None, "recall": 0.0}
    return {"alerts_per_week": round(float(a.mean() * days_per_week), 2),
            "precision": round(float(y[a].mean()), 3), "recall": round(float(a[y == 1].mean()), 3)}


results = {}
data = {}
for name in ["pmdata", "lifesnaps", "openmhc"]:
    d, feats = prepare(name)
    data[name] = (d, feats)
    results.setdefault("datasets", {})[name] = {"persons": int(d.person_id.nunique()), "days": int(len(d)),
                                                 "features": feats}
    print(name, d.person_id.nunique(), "persons", len(d), "days")

# ---------------------------------------------------- within-dataset comparison
rows = []
for name, (d, feats) in data.items():
    tr, te = d[d.split == "train"], d[d.split == "test"]
    # 1 check-in only (persistence of today's mood)
    m = LogisticRegression().fit(tr[["checkin_z"]].fillna(0), tr.y)
    p1 = m.predict_proba(te[["checkin_z"]].fillna(0))[:, 1]
    # 2 global wearable-only
    g2 = lgb.LGBMClassifier(**LGB).fit(tr[feats], tr.y)
    p2 = g2.predict_proba(te[feats])[:, 1]
    # 3 global wearable + check-in
    f3 = feats + ["checkin_z"]
    g3 = lgb.LGBMClassifier(**LGB).fit(tr[f3], tr.y)
    p3 = g3.predict_proba(te[f3])[:, 1]
    thr3 = np.quantile(g3.predict_proba(tr[f3])[:, 1], 0.80)
    gate3 = np.quantile(g3.predict_proba(tr[f3])[:, 1], 0.90)
    # 4 personal logistic regression per person (wearable + check-in), fallback to global if one class
    p4 = np.zeros(len(te)); zc = [f for f in f3 if f.endswith("_z")] + ["checkin_z"]
    for pid in te.person_id.unique():
        trp, tep = tr[tr.person_id == pid], te.person_id == pid
        if trp.y.nunique() == 2 and len(trp) >= 15:
            lr = LogisticRegression(C=0.3, max_iter=500).fit(trp[zc].fillna(0), trp.y)
            p4[tep.values] = lr.predict_proba(te.loc[tep, zc].fillna(0))[:, 1]
        else:
            p4[tep.values] = p3[tep.values]
    cands = [("check-in only", p1), ("global: wearable only", p2), ("global: wearable + check-in", p3),
             ("personal: wearable + check-in", p4)]
    if HORIZON == 0:
        cands = [("global: wearable only", p2)]
    for label, p in cands:
        r = {"dataset": name, "model": label, **metrics(te.y.values, p, te.person_id.values)}
        rows.append(r)
    if HORIZON == 1:
        r = rows[-2]
        r.update({f"alert_{k}": v for k, v in alert_stats(te.y.values, p3, thr3).items()})
        r.update({f"gate_{k}": v for k, v in alert_stats(te.y.values, p3, gate3).items()})
    # SHAP for the global wearable + check-in model
    try:
        import shap
        sv = shap.TreeExplainer(g3).shap_values(te[f3])
        sv = sv[1] if isinstance(sv, list) else sv
        imp = pd.Series(np.abs(sv).mean(0), index=f3).sort_values(ascending=False)
        results.setdefault("shap_top", {})[name] = {k: round(float(v), 4) for k, v in imp.head(10).items()}
    except Exception as e:
        results.setdefault("shap_top", {})[name] = f"shap failed: {e}"

within = pd.DataFrame(rows)
within.to_csv(RES / f"phase4_within_dataset{SUF}.csv", index=False)
print(within[["dataset", "model", "n_days", "base_rate", "auroc", "auroc_ci95", "per_person_auroc_median"]].to_string())

# ---------------------------------------------------- leave-one-dataset-out (shared wearable features)
lodo = []
pairs = [("pmdata", "lifesnaps"), ("lifesnaps", "pmdata"), ("openmhc", "lifesnaps"), ("lifesnaps", "openmhc")]
for a, b in pairs:
    fa, fb = set(data[a][1]), set(data[b][1])
    common = [f for f in data[a][1] if f in fb]
    if not [f for f in common if f.endswith("_z")]:
        continue
    da, db = data[a][0], data[b][0]
    m = lgb.LGBMClassifier(**LGB).fit(da[common], da.y)
    te = db[db.split == "test"]
    p = m.predict_proba(te[common])[:, 1]
    # reference: same features trained within b
    trb = db[db.split == "train"]
    mb = lgb.LGBMClassifier(**LGB).fit(trb[common], trb.y)
    pb = mb.predict_proba(te[common])[:, 1]
    lodo.append({"train_on": a, "test_on": b, "shared_features": len(common),
                 "auroc_transfer": metrics(te.y.values, p, te.person_id.values).get("auroc"),
                 "auroc_within_b": metrics(te.y.values, pb, te.person_id.values).get("auroc")})
lodo = pd.DataFrame(lodo)
lodo.to_csv(RES / f"phase4_leave_one_dataset_out{SUF}.csv", index=False)
print(lodo.to_string())

# ---------------------------------------------------- app model: PMData + LifeSnaps, Apple-Watch-available features
app_feats = ["rhr_z", "sleep_min_z", "steps_z", "active_min_z", "rhr_z_m3", "sleep_min_z_m3", "steps_z_m3",
             "active_min_z_m3", "dow", "checkin_z"]
pool = pd.concat([data["pmdata"][0], data["lifesnaps"][0]], ignore_index=True)
for f in app_feats:
    if f not in pool:
        pool[f] = np.nan
app = lgb.LGBMClassifier(**LGB).fit(pool[app_feats], pool.y)
import joblib
if HORIZON == 1:
  ptr = app.predict_proba(pool[app_feats])[:, 1]
  joblib.dump({"model": app, "features": app_feats, "alert": float(np.quantile(ptr, 0.80)), "gate": float(np.quantile(ptr, 0.90)),
             "note": "trained on PMData + LifeSnaps (all days); v1 demo model, not a medical device"},
            MODELS / "app_model_v1.joblib")

# ---------------------------------------------------- figure
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
models = within.model.unique(); x = np.arange(len(within.dataset.unique()))
for j, (col, sub) in enumerate([("auroc", "pooled over all test days"), ("per_person_auroc_median", "median per person (within-person)")]):
    ax = axs[j]
    for i, mname in enumerate(models):
        s = within[within.model == mname].set_index("dataset").reindex(within.dataset.unique())
        ax.bar(x + i * (0.8 / len(models)) - 0.3, s[col] if col in s else np.nan, width=0.8 / len(models), label=mname)
    ax.axhline(0.5, color="grey", lw=1, ls="--"); ax.text(len(x) - 0.45, 0.51, "chance", color="grey", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(within.dataset.unique()); ax.set_ylim(0.3, 0.9)
    ax.set_ylabel("AUROC on later (test) days"); ax.set_xlabel(sub)
ax = axs[0]
ax.set_title("Forecasting tomorrow's hard day" if HORIZON == 1 else "Same-day: watch data vs today's rating")
axs[0].legend(fontsize=7, ncol=2); fig.tight_layout(); fig.savefig(FIG / f"phase4_forecast_auroc{SUF}.png", dpi=150)

with open(RES / f"phase4_summary{SUF}.json", "w") as fh:
    json.dump(results, fh, indent=1, default=str)
print(json.dumps(results.get("shap_top"), indent=1))
