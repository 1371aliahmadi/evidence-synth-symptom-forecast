"""Phase 4c (v1.3): per-person evaluation, persistence baseline, hierarchical model, new targets, longer trends.

What is new compared with v1.1 (phase4b):
- headline metric = per-person AUROC (distribution: median, IQR, share > 0.55, number of scorable persons),
  plus pooled AUROC, PR-AUC, Brier score, calibration table, recall/precision at <= 1 alert per week
- naive persistence baseline: "tomorrow is hard if today was hard"
- hierarchical model (empirical-Bayes shrinkage): each person's logistic coefficients are pulled toward the
  population coefficients with weight w = n / (n + k); k chosen on validation (Jaques et al. 2017 motivate
  combining population and personal learning)
- longer trends: 7- and 14-day means of the within-person z-scores; 7-day sleep-duration variability
- targets: (1) hard day tomorrow (worst 20% + worse than usual; sensitivity check with 25%),
  (2) continuous: how much worse than usual tomorrow is (z), (3) rough stretch: >= 2 hard days in the next 3 days,
  with lead time (how many days before a stretch the first alert came)
Split: per person, time-ordered 60% train / 20% validation / 20% test. Only aggregates are written.
"""
import sys, json, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import lightgbm as lgb
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, mean_absolute_error
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bw.config import DATA_OUT, RES, FIG, MIN_LABELLED_DAYS, RANDOM_SEED
from bw.features import complete_days, rolling_z, WEARABLE
from bw.models import logit, apply_platt

warnings.filterwarnings("ignore")
rng = np.random.default_rng(RANDOM_SEED)
DATASETS = ["pmdata", "lifesnaps", "openmhc_hourly"]


# ------------------------------------------------------------------ data
def prepare(name, q=0.80):
    df = pd.read_parquet(DATA_OUT / f"daily_{name}.parquet")
    if name.startswith("openmhc"):
        keep = df.groupby("person_id")["badness"].count()
        df = df[df.person_id.isin(keep[keep >= MIN_LABELLED_DAYS].index)]
    df = complete_days(df)
    have = [c for c in WEARABLE if c in df and df[c].notna().any()]
    df = rolling_z(df, have)
    zc = [c + "_z" for c in have if c + "_z" in df]
    df = df.sort_values(["person_id", "date"])
    g = df.groupby("person_id")
    for c in zc:
        for w, mp in [(3, 1), (7, 3), (14, 5)]:
            df[f"{c}_m{w}"] = g[c].transform(lambda s: s.rolling(w, min_periods=mp).mean())
    if "sleep_min" in df and df["sleep_min"].notna().any():
        df["sleep_sd7"] = g["sleep_min"].transform(lambda s: s.rolling(7, min_periods=4).std())
    df["dow"] = df["date"].dt.dayofweek
    extra = [c for c in ["onset_sd7", "sleep_sd7"] if c in df and df[c].notna().any()]
    feats = zc + [f"{c}_m{w}" for c in zc for w in (3, 7, 14)] + extra + ["dow"]

    parts = []
    for pid, p in df.groupby("person_id"):
        p = p.sort_values("date").copy()
        lab = p[p["badness"].notna()]
        if len(lab) < MIN_LABELLED_DAYS:
            continue
        early = lab.iloc[: int(len(lab) * 0.6)]                      # thresholds from early days only
        thr, med = early["badness"].quantile(q), early["badness"].median()
        mu, sd = early["badness"].mean(), early["badness"].std(ddof=0) or 1.0
        hard = ((p["badness"] >= thr) & (p["badness"] > med)).astype(float).where(p["badness"].notna())
        p["hard_today"] = hard
        p["y"] = hard.shift(-1)
        p["yc"] = (p["badness"].shift(-1) - mu) / sd
        nxt = pd.concat([hard.shift(-k) for k in (1, 2, 3)], axis=1)
        p["y_ep"] = ((nxt.sum(axis=1) >= 2).astype(float)).where(nxt.notna().sum(axis=1) >= 2)
        p["checkin_z"] = (p["badness"] - mu) / sd
        p["onset"] = ((hard == 1) & (hard.shift(1) == 0) & (hard.shift(2) == 0)).astype(int)
        use = p["y"].notna() & p[zc].notna().any(axis=1)
        u = p[use].copy()
        if len(u) < MIN_LABELLED_DAYS:
            continue
        n = len(u); a, b = int(n * 0.6), int(n * 0.8)
        u["split"] = ["train"] * a + ["val"] * (b - a) + ["test"] * (n - b)
        if u.loc[u.split == "train", "y"].nunique() < 2:
            continue
        # keep the full calendar of this person for lead-time analysis
        p["split"] = np.nan; p.loc[u.index, "split"] = u["split"]
        p["usable"] = use
        parts.append(p)
    d = pd.concat(parts, ignore_index=True); d["dataset"] = name
    return d, feats


# ------------------------------------------------------------------ metrics
def per_person(y, p, g):
    df = pd.DataFrame({"y": y, "p": p, "g": g}); out = []
    for _, v in df.groupby("g"):
        if v.y.nunique() == 2 and len(v) >= 6:
            out.append(roc_auc_score(v.y, v.p))
    out = np.array(out)
    if len(out) == 0:
        return {"persons_scorable": 0}
    from scipy.stats import wilcoxon
    pw = float(wilcoxon(out - 0.5).pvalue) if len(out) >= 6 and np.any(out != 0.5) else None
    return {"persons_scorable": int(len(out)), "pp_auroc_median": round(float(np.median(out)), 3),
            "wilcoxon_p_vs_chance": round(pw, 3) if pw is not None else None,
            "pp_auroc_iqr": [round(float(np.percentile(out, 25)), 3), round(float(np.percentile(out, 75)), 3)],
            "pp_share_above_055": round(float((out > 0.55).mean()), 3)}


def threshold_1_per_week(p_val, y_val):
    best = (None, -1)
    for t in np.unique(np.round(p_val, 4)):
        a = p_val >= t
        if 0 < a.mean() <= 1 / 7 and a.sum() >= 3 and y_val[a].mean() > best[1]:
            best = (float(t), float(y_val[a].mean()))
    return best[0] if best[0] is not None else float(np.quantile(p_val, 6 / 7))


def binary_metrics(te, p, thr):
    y, g = te.y.values, te.person_id.values
    r = {"test_days": int(len(te)), "test_persons": int(te.person_id.nunique()), "base_rate": round(float(y.mean()), 3)}
    if len(np.unique(y)) == 2:
        r.update({"pooled_auroc": round(roc_auc_score(y, p), 3), "pr_auc": round(average_precision_score(y, p), 3)})
    r.update(per_person(y, p, g))
    r["brier"] = round(float(brier_score_loss(y, np.clip(p, 0, 1))), 4)
    a = p >= thr
    r.update({"alerts_per_week": round(float(a.mean() * 7), 2),
              "precision_at_alert": round(float(y[a].mean()), 3) if a.any() else None,
              "recall_at_alert": round(float(a[y == 1].mean()), 3) if (y == 1).any() else None})
    return r


# ------------------------------------------------------------------ models
def X(df, f):
    return df[f].astype(float).fillna(0.0).values


def fit_lr(Xa, y, C):
    return LogisticRegression(C=C, max_iter=2000).fit(Xa, y)


def hierarchical(tr, va, te, f, C=0.3):
    """Empirical-Bayes shrinkage of per-person logistic coefficients toward the population model."""
    mu, sd = tr[f].astype(float).mean(), tr[f].astype(float).std().replace(0, 1).fillna(1)
    Z = lambda df: ((df[f].astype(float) - mu) / sd).fillna(0.0).values
    glob = fit_lr(Z(tr), tr.y, C)
    bg = np.r_[glob.intercept_, glob.coef_[0]]
    per = {}
    for pid, v in tr.groupby("person_id"):
        if v.y.nunique() == 2 and len(v) >= 10:
            m = fit_lr(Z(v), v.y, C); per[pid] = (np.r_[m.intercept_, m.coef_[0]], len(v))

    def predict(df, k):
        out = np.zeros(len(df)); Zd = Z(df)
        for i, pid in enumerate(df.person_id.values):
            b = bg
            if pid in per:
                bi, n = per[pid]; w = n / (n + k); b = w * bi + (1 - w) * bg
            out[i] = 1 / (1 + np.exp(-(b[0] + Zd[i] @ b[1:])))
        return out
    best = None
    for k in [10, 30, 100, 300]:
        pv = predict(va, k)
        s = per_person(va.y.values, pv, va.person_id.values).get("pp_auroc_median", 0.5)
        if best is None or s > best[0]:
            best = (s, k, pv)
    return best[1], best[2], predict(te, best[1])


def run_binary(d, feats, name, q_label="20%"):
    tr, va, te = (d[d.split == s] for s in ("train", "val", "test"))
    fl = [c for c in feats if c != "dow"] + ["checkin_z"]
    rows, preds = [], {}

    def add(model, pv, pt, calibrate=True):
        if calibrate:
            ab = (lambda c: (float(c.coef_[0, 0]), float(c.intercept_[0])))(
                LogisticRegression().fit(logit(pv).reshape(-1, 1), va.y))
            pv, pt = apply_platt(pv, ab), apply_platt(pt, ab)
        thr = threshold_1_per_week(pv, va.y.values)
        r = {"dataset": name, "target": f"hard day ({q_label})", "model": model, **binary_metrics(te, pt, thr)}
        rows.append(r); preds[model] = (pt, thr)

    # 0 persistence
    base = tr.y.mean()
    add("persistence (today hard -> tomorrow hard)", va.hard_today.fillna(base).values, te.hard_today.fillna(base).values, calibrate=False)
    # 1 check-in only
    m = fit_lr(X(tr, ["checkin_z"]), tr.y, 1.0)
    add("check-in only (logistic)", m.predict_proba(X(va, ["checkin_z"]))[:, 1], m.predict_proba(X(te, ["checkin_z"]))[:, 1])
    # 2 global LightGBM (wearable + trends + check-in)
    best = None
    for n, l, mcs in [(100, 7, 60), (250, 7, 25), (100, 15, 60)]:
        g = lgb.LGBMClassifier(n_estimators=n, learning_rate=0.04, num_leaves=l, min_child_samples=mcs, subsample=0.8,
                               subsample_freq=1, colsample_bytree=0.8, random_state=RANDOM_SEED, verbose=-1)
        g.fit(tr[feats + ["checkin_z"]], tr.y)
        pv = g.predict_proba(va[feats + ["checkin_z"]])[:, 1]
        s = roc_auc_score(va.y, pv) if va.y.nunique() == 2 else 0.5
        if best is None or s > best[0]:
            best = (s, g, pv)
    add("global gradient boosting (wearable + trends + check-in)", best[2], best[1].predict_proba(te[feats + ["checkin_z"]])[:, 1])
    # 3 personal logistic (each person alone; fallback global)
    glob = fit_lr(X(tr, fl), tr.y, 0.3)
    def personal(df):
        out = glob.predict_proba(X(df, fl))[:, 1]
        for pid, v in tr.groupby("person_id"):
            if v.y.nunique() == 2 and len(v) >= 10:
                mi = fit_lr(X(v, fl), v.y, 0.3); sel = (df.person_id == pid).values
                if sel.any(): out[sel] = mi.predict_proba(X(df[sel], fl))[:, 1]
        return out
    add("personal logistic (each person alone)", personal(va), personal(te))
    # 4 global logistic
    add("global logistic", glob.predict_proba(X(va, fl))[:, 1], glob.predict_proba(X(te, fl))[:, 1])
    # 5 hierarchical
    k, pv, pt = hierarchical(tr, va, te, fl)
    add(f"hierarchical (shrinkage, k={k})", pv, pt)
    return rows, preds, te


def lead_time(d, te, pt, thr):
    """Share of rough-stretch onsets in the test period preceded by an alert 1-3 days earlier."""
    alerts = pd.Series(pt >= thr, index=te.index)
    hits, total, leads = 0, 0, []
    for pid, p in d[d.person_id.isin(te.person_id.unique())].groupby("person_id"):
        p = p.sort_values("date")
        test_idx = p.index[p.split == "test"]
        if len(test_idx) == 0:
            continue
        start = p.loc[test_idx[0], "date"]
        for i in p.index[(p.onset == 1) & (p.date > start + pd.Timedelta(days=3))]:
            total += 1
            prior = [j for j in p.index if 1 <= (p.loc[i, "date"] - p.loc[j, "date"]).days <= 3 and j in alerts.index and alerts[j]]
            if prior:
                hits += 1; leads.append(max((p.loc[i, "date"] - p.loc[j, "date"]).days for j in prior))
    return {"stretch_onsets": total, "share_with_alert_1_3_days_before": round(hits / total, 3) if total else None,
            "median_lead_days": float(np.median(leads)) if leads else None}


# ------------------------------------------------------------------ run
all_rows, cont_rows, ep_rows, lead_rows, calib = [], [], [], [], []
for name in DATASETS:
    d, feats = prepare(name)
    print(name, d.loc[d.usable == True, "person_id"].nunique(), "persons", int((d.usable == True).sum()), "usable days")
    rows, preds, te = run_binary(d[d.usable == True], feats, name)
    all_rows += rows
    for mname in [k for k in preds if k.startswith("hierarchical")] + ["global gradient boosting (wearable + trends + check-in)"]:
        lr = lead_time(d, te, *preds[mname]); lead_rows.append({"dataset": name, "model": mname, **lr})
        pt = preds[mname][0]
        bins = pd.qcut(pt, 5, duplicates="drop")
        for b, v in pd.DataFrame({"p": pt, "y": te.y.values}).groupby(bins):
            calib.append({"dataset": name, "model": mname, "mean_predicted": round(v.p.mean(), 3), "observed_rate": round(v.y.mean(), 3), "n": len(v)})
    # sensitivity: 25% threshold
    d25, _ = prepare(name, q=0.75)
    r25, _, _ = run_binary(d25[d25.usable == True], feats, name, q_label="25%")
    all_rows += [r for r in r25 if r["model"].startswith(("hierarchical", "global gradient", "persistence", "check-in"))]
    # continuous target
    u = d[d.usable == True]; tr, te_ = u[u.split == "train"], u[u.split == "test"]
    trc, tec = tr[tr.yc.notna()], te_[te_.yc.notna()]
    f = feats + ["checkin_z"]
    for mname, pred in [("persistence (today's level)", tec.checkin_z.fillna(0).values),
                        ("global ridge", Ridge(alpha=10).fit(X(trc, f), trc.yc).predict(X(tec, f))),
                        ("global gradient boosting", lgb.LGBMRegressor(n_estimators=150, learning_rate=0.04, num_leaves=7, min_child_samples=40,
                                                                       random_state=RANDOM_SEED, verbose=-1).fit(trc[f], trc.yc).predict(tec[f]))]:
        sp = [spearmanr(v.yc, v.p).correlation for _, v in pd.DataFrame({"yc": tec.yc.values, "p": pred, "g": tec.person_id.values}).groupby("g") if len(v) >= 6 and v.yc.nunique() > 1]
        cont_rows.append({"dataset": name, "model": mname, "mae": round(mean_absolute_error(tec.yc, pred), 3),
                          "mae_predict_usual": round(mean_absolute_error(tec.yc, np.zeros(len(tec))), 3),
                          "per_person_spearman_median": round(float(np.nanmedian(sp)), 3) if sp else None, "persons": len(sp)})
    # rough stretch target
    tre, tee = tr[tr.y_ep.notna()], te_[te_.y_ep.notna()]
    if tre.y_ep.nunique() == 2 and tee.y_ep.nunique() == 2:
        gm = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.04, num_leaves=7, min_child_samples=40, random_state=RANDOM_SEED, verbose=-1).fit(tre[f], tre.y_ep)
        for mname, pred in [("persistence (today hard)", tee.hard_today.fillna(tre.y_ep.mean()).values), ("global gradient boosting", gm.predict_proba(tee[f])[:, 1])]:
            ep_rows.append({"dataset": name, "model": mname, "base_rate": round(float(tee.y_ep.mean()), 3),
                            "pooled_auroc": round(roc_auc_score(tee.y_ep, pred), 3),
                            **per_person(tee.y_ep.values, pred, tee.person_id.values)})

B = pd.DataFrame(all_rows); B.to_csv(RES / "phase4c_v13_binary.csv", index=False)
pd.DataFrame(cont_rows).to_csv(RES / "phase4c_v13_continuous.csv", index=False)
pd.DataFrame(ep_rows).to_csv(RES / "phase4c_v13_rough_stretch.csv", index=False)
pd.DataFrame(lead_rows).to_csv(RES / "phase4c_v13_lead_time.csv", index=False)
pd.DataFrame(calib).to_csv(RES / "phase4c_v13_calibration.csv", index=False)
pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 48)
print(B[["dataset", "target", "model", "persons_scorable", "pp_auroc_median", "pp_auroc_iqr", "pp_share_above_055", "wilcoxon_p_vs_chance", "pooled_auroc", "pr_auc", "base_rate", "brier", "alerts_per_week", "precision_at_alert", "recall_at_alert"]].to_string())
print(pd.DataFrame(cont_rows).to_string()); print(pd.DataFrame(ep_rows).to_string()); print(pd.DataFrame(lead_rows).to_string())

# figures: per-person AUROC (20% target) and calibration
main = B[B.target == "hard day (20%)"]
fig, ax = plt.subplots(1, len(DATASETS), figsize=(15, 4), sharey=True)
for i, name in enumerate(DATASETS):
    s = main[main.dataset == name]
    ax[i].barh(range(len(s)), s.pp_auroc_median, color="#2f4fd1")
    for j, (_, r) in enumerate(s.iterrows()):
        if isinstance(r.pp_auroc_iqr, list):
            ax[i].plot(r.pp_auroc_iqr, [j, j], color="#172033", lw=2)
    ax[i].axvline(0.5, color="grey", ls="--", lw=1); ax[i].set_xlim(0.2, 0.9)
    ax[i].set_title(f"{name}"); ax[i].set_xlabel("per-person AUROC (median, IQR)")
    ax[i].set_yticks(range(len(s))); ax[i].set_yticklabels([m[:38] for m in s.model], fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "phase4c_per_person_auroc.png", dpi=150)
C = pd.DataFrame(calib)
fig, ax = plt.subplots(figsize=(5, 4.5))
for (name, mname), v in C.groupby(["dataset", "model"]):
    if mname.startswith("hierarchical"):
        ax.plot(v.mean_predicted, v.observed_rate, marker="o", label=name)
ax.plot([0, 1], [0, 1], color="grey", ls="--"); ax.set_xlim(0, 0.7); ax.set_ylim(0, 0.7)
ax.set_xlabel("predicted risk (calibrated)"); ax.set_ylabel("observed share of hard days"); ax.set_title("Calibration, hierarchical model")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(FIG / "phase4c_calibration.png", dpi=150)
