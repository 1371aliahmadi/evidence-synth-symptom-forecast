"""Phase 4d (v1.4): does the v1.3 'below chance' result come from the label definition or the evaluation design?

Changes after the Gemini review of v1.3:
1. Labels: FIXED (v1.3 style: hard-day cut-off from each person's early days) vs ROLLING (cut-off from the person's
   previous 28 rated days only: hard = >= rolling 80th percentile AND > rolling median). Rolling labels follow the
   person if their usual level drifts.
2. Evaluation: expanding-window walk-forward per person (train on everyone's days before position c_k of their own
   timeline, test on the next block; c = 0.40, 0.55, 0.70, 0.85, 1.0), so ~60% of each person's days are test days.
3. Metrics that do not drop persons with no hard days: per-person Brier score improvement over the person's own base
   rate (Brier skill), continuous within-person R2 skill over 'as usual'; per-person AUROC is kept for comparison.
4. Features: within-person z-scores (as before) + between-person means from past days only (Mundlak/hybrid idea:
   separate 'who' from 'when') + missingness indicators (missing sleep / heart rate / steps, days since last check-in).
5. Targets: hard day tomorrow; same-day hard day from wearables only (last night's sleep, today's heart rate, activity);
   continuous 'how much worse than usual tomorrow'.
Only aggregates are written.
Usage: python scripts/phase4d_v14.py <pmdata|lifesnaps|openmhc_hourly|all|summary>
"""
import sys, json, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import lightgbm as lgb
from scipy.stats import wilcoxon, spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from bw.config import DATA_OUT, RES, FIG, MIN_LABELLED_DAYS, RANDOM_SEED
from bw.features import complete_days, rolling_z, WEARABLE

warnings.filterwarnings("ignore")
CUTS = [0.40, 0.55, 0.70, 0.85, 1.0001]
WIN, MINP = 28, 10


def prepare(name):
    df = pd.read_parquet(DATA_OUT / f"daily_{name}.parquet")
    keep = df.groupby("person_id")["badness"].count()
    df = df[df.person_id.isin(keep[keep >= MIN_LABELLED_DAYS].index)]
    df = complete_days(df)
    have = [c for c in WEARABLE if c in df and df[c].notna().any()]
    df = rolling_z(df, have)
    zc = [c + "_z" for c in have if c + "_z" in df]
    df = df.sort_values(["person_id", "date"]).reset_index(drop=True)
    g = df.groupby("person_id")
    for c in zc:
        for w, mp in [(3, 1), (7, 3)]:
            df[f"{c}_m{w}"] = g[c].transform(lambda s: s.rolling(w, min_periods=mp).mean())
    if "sleep_min" in df:
        df["sleep_sd7"] = g["sleep_min"].transform(lambda s: s.rolling(7, min_periods=4).std())
    # between-person part (past only): expanding person mean of raw values
    betw = []
    for c in [x for x in ["rhr", "sleep_min", "steps", "hrv"] if x in have] + ["badness"]:
        df[f"{c}_pmean"] = g[c].transform(lambda s: s.shift(1).expanding(min_periods=5).mean()); betw.append(f"{c}_pmean")
    # missingness
    miss = []
    for c in [x for x in ["sleep_min", "rhr", "steps"] if x in have]:
        df[f"miss_{c}"] = df[c].isna().astype(float); miss.append(f"miss_{c}")
    last = df["date"].where(df["badness"].notna())
    df["days_since_checkin"] = (df["date"] - g["date"].transform(lambda s: last.loc[s.index].shift(1).ffill())).dt.days.clip(0, 30)
    miss.append("days_since_checkin")
    df["dow"] = df["date"].dt.dayofweek
    extra = [c for c in ["onset_sd7", "sleep_sd7"] if c in df and df[c].notna().any()]
    wfeat = zc + [f"{c}_m{w}" for c in zc for w in (3, 7)] + extra

    parts = []
    for pid, p in df.groupby("person_id"):
        p = p.copy()
        b = p["badness"]
        lab = b.dropna()
        if len(lab) < MIN_LABELLED_DAYS:
            continue
        # rolling (past 28 rated days) cut-offs, aligned back to calendar
        r_thr = lab.shift(1).rolling(WIN, min_periods=MINP).quantile(0.8)
        r_med = lab.shift(1).rolling(WIN, min_periods=MINP).median()
        r_mu = lab.shift(1).rolling(WIN, min_periods=MINP).mean()
        r_sd = lab.shift(1).rolling(WIN, min_periods=MINP).std().replace(0, np.nan)
        hard_r = ((lab >= r_thr) & (lab > r_med)).astype(float).where(r_thr.notna())
        z_r = ((lab - r_mu) / r_sd).clip(-5, 5)
        # fixed cut-off from the burn-in part (first 40% of rated days), as in v1.3 but without overlap with test blocks
        early = lab.iloc[: max(int(len(lab) * CUTS[0]), MINP)]
        hard_f = ((lab >= early.quantile(0.8)) & (lab > early.median())).astype(float)
        for nm, s in [("hard_roll", hard_r), ("hard_fix", hard_f), ("z_roll", z_r)]:
            p[nm] = s.reindex(p.index)
        p["checkin_z"] = p["z_roll"]
        for nm in ["hard_roll", "hard_fix", "z_roll"]:
            p[f"next_{nm}"] = p[nm].shift(-1)
        p["has_wear"] = p[zc].notna().any(axis=1)
        parts.append(p)
    d = pd.concat(parts, ignore_index=True)
    d["dataset"] = name
    return d, wfeat, betw, miss


def positions(d, ycol, need_wear=False):
    m = d[ycol].notna()
    if need_wear:
        m &= d["has_wear"]
    u = d[m].copy()
    u["pos"] = u.groupby("person_id").cumcount() / u.groupby("person_id")[ycol].transform("count")
    return u


def walk_forward(u, ycol, feats, kind="binary"):
    """Return test rows with predictions of each model, across the 4 walk-forward blocks."""
    out = []
    for k in range(len(CUTS) - 1):
        tr = u[u.pos < CUTS[k]]; te = u[(u.pos >= CUTS[k]) & (u.pos < CUTS[k + 1])].copy()
        if len(te) == 0 or tr[ycol].nunique() < 2:
            continue
        mu = tr[feats].astype(float).mean(); sd = tr[feats].astype(float).std().replace(0, 1).fillna(1)
        Z = lambda df: ((df[feats].astype(float) - mu) / sd).fillna(0.0).values
        if kind == "binary":
            # reference = the person's own hard-day rate so far, pulled toward the group rate when the person has few
            # days (k = 20 pseudo-days); an unshrunk personal rate is too noisy early on and would flatter every model
            gm = tr[ycol].mean(); st = tr.groupby("person_id")[ycol].agg(["sum", "count"])
            ref = (st["sum"] + 20 * gm) / (st["count"] + 20)
            te["p_ref"] = te.person_id.map(ref).fillna(gm).values
            if "hard_today" in te:
                rates = tr.groupby(tr["hard_today"].fillna(-1))[ycol].mean()
                te["p_persist"] = te["hard_today"].fillna(-1).map(rates).fillna(tr[ycol].mean()).values
            lr = LogisticRegression(C=0.3, max_iter=2000).fit(Z(tr), tr[ycol])
            te["p_logistic"] = lr.predict_proba(Z(te))[:, 1]
            gb = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.04, num_leaves=7, min_child_samples=40,
                                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                    random_state=RANDOM_SEED, verbose=-1).fit(tr[feats].astype(float), tr[ycol])
            te["p_gboost"] = gb.predict_proba(te[feats].astype(float))[:, 1]
        else:
            te["p_ref"] = 0.0                                    # 'as usual'
            te["p_persist"] = te["z_roll"].fillna(0).values * 0.5 if "z_roll" in te else 0.0
            rg = Ridge(alpha=10.0).fit(Z(tr), tr[ycol]); te["p_ridge"] = rg.predict(Z(te))
            gb = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.04, num_leaves=7, min_child_samples=40,
                                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                   random_state=RANDOM_SEED, verbose=-1).fit(tr[feats].astype(float), tr[ycol])
            te["p_gboost"] = gb.predict(te[feats].astype(float))
        te["block"] = k
        out.append(te)
    return pd.concat(out) if out else None


def score_binary(te, ycol, model):
    y, p, r, g = te[ycol].values, te[f"p_{model}"].values, te["p_ref"].values, te.person_id.values
    df = pd.DataFrame({"y": y, "p": p, "r": r, "g": g})
    auc, dif, bss_num, bss_den = [], [], 0.0, 0.0
    for _, v in df.groupby("g"):
        if len(v) >= 10:
            bm, br = ((v.p - v.y) ** 2).mean(), ((v.r - v.y) ** 2).mean()
            dif.append(br - bm); bss_num += ((v.p - v.y) ** 2).sum(); bss_den += ((v.r - v.y) ** 2).sum()
        if v.y.nunique() == 2 and len(v) >= 6:
            auc.append(roc_auc_score(v.y, v.p))
    auc, dif = np.array(auc), np.array(dif)
    res = {"test_days": int(len(te)), "persons_brier": int(len(dif)), "persons_auroc": int(len(auc)),
           "base_rate": round(float(y.mean()), 3),
           "brier_skill_within": round(1 - bss_num / bss_den, 4) if bss_den > 0 else None,
           "share_persons_better_than_own_rate": round(float((dif > 0).mean()), 3) if len(dif) else None,
           "wilcoxon_p_brier": round(float(wilcoxon(dif).pvalue), 4) if len(dif) >= 6 and np.any(dif != 0) else None}
    if len(auc):
        res.update({"pp_auroc_median": round(float(np.median(auc)), 3),
                    "pp_auroc_iqr": [round(float(np.percentile(auc, 25)), 3), round(float(np.percentile(auc, 75)), 3)],
                    "wilcoxon_p_auroc": round(float(wilcoxon(auc - 0.5).pvalue), 4) if len(auc) >= 6 and np.any(auc != 0.5) else None})
    if len(np.unique(y)) == 2:
        res["pooled_auroc"] = round(float(roc_auc_score(y, p)), 3)
    return res


def score_cont(te, ycol, model):
    df = pd.DataFrame({"y": te[ycol].values, "p": te[f"p_{model}"].values, "g": te.person_id.values})
    num = den = 0.0; dif, rho = [], []
    for _, v in df.groupby("g"):
        if len(v) >= 10:
            sm, su = ((v.p - v.y) ** 2).sum(), (v.y ** 2).sum()
            num += sm; den += su; dif.append((su - sm) / len(v))
            if v.p.nunique() > 1 and v.y.nunique() > 1:
                rho.append(spearmanr(v.y, v.p).correlation)
    dif = np.array(dif)
    return {"test_days": int(len(df)), "persons": int(len(dif)),
            "r2_skill_vs_usual_within": round(1 - num / den, 4) if den > 0 else None,
            "share_persons_better_than_usual": round(float((dif > 0).mean()), 3) if len(dif) else None,
            "wilcoxon_p": round(float(wilcoxon(dif).pvalue), 4) if len(dif) >= 6 and np.any(dif != 0) else None,
            "pp_spearman_median": round(float(np.nanmedian(rho)), 3) if rho else None}


def run(name):
    d, wfeat, betw, miss = prepare(name)
    rows = []
    for lab in ["hard_fix", "hard_roll"]:
        d["hard_today"] = d[lab]
        # A) tomorrow, everything known tonight
        f_all = wfeat + betw + miss + ["checkin_z", "hard_today", "dow"]
        u = positions(d, f"next_{lab}")
        te = walk_forward(u, f"next_{lab}", f_all)
        if te is not None:
            for m in ["persist", "logistic", "gboost"]:
                rows.append({"dataset": name, "labels": lab.split("_")[1], "target": "hard day tomorrow",
                             "model": m, **score_binary(te, f"next_{lab}", m)})
        # B) same day, wearables only (no check-in): last night's sleep, today's heart rate and activity
        f_w = wfeat + [b for b in betw if b != "badness_pmean"] + miss[:-1] + ["dow"]
        u = positions(d, lab, need_wear=True)
        te = walk_forward(u.drop(columns=["hard_today"]), lab, f_w)
        if te is not None:
            for m in ["logistic", "gboost"]:
                rows.append({"dataset": name, "labels": lab.split("_")[1], "target": "hard day today (wearables only)",
                             "model": m, **score_binary(te, lab, m)})
    # C) continuous, rolling only
    f_all = wfeat + betw + miss + ["checkin_z", "dow"]
    u = positions(d, "next_z_roll")
    te = walk_forward(u, "next_z_roll", f_all, kind="cont")
    if te is not None:
        for m in ["persist", "ridge", "gboost"]:
            rows.append({"dataset": name, "labels": "roll", "target": "how much worse than usual tomorrow (z)",
                         "model": m, **score_cont(te, "next_z_roll", m)})
    out = RES / f"phase4d_v14_{name}.json"
    out.write_text(json.dumps(rows, indent=1))
    T = pd.DataFrame(rows)
    T["target"] = T["target"].str[:22]
    keep = ["labels", "target", "model", "persons_brier", "brier_skill_within", "share_persons_better_than_own_rate",
            "wilcoxon_p_brier", "persons_auroc", "pp_auroc_median", "wilcoxon_p_auroc", "pooled_auroc",
            "persons", "r2_skill_vs_usual_within", "share_persons_better_than_usual", "wilcoxon_p", "pp_spearman_median"]
    pd.set_option("display.width", 400)
    print(T[[c for c in keep if c in T]].rename(columns=lambda c: c.replace("share_persons_better_than", "better")
                                                .replace("wilcoxon_p", "p").replace("brier_skill_within", "BSS")
                                                .replace("r2_skill_vs_usual_within", "R2skill")).to_string())


def summary():
    rows = []
    for n in ["pmdata", "lifesnaps", "openmhc_hourly"]:
        f = RES / f"phase4d_v14_{n}.json"
        if f.exists():
            rows += json.loads(f.read_text())
    S = pd.DataFrame(rows)
    S.to_csv(RES / "phase4d_v14_summary.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["dataset", "labels", "target", "model", "persons_brier", "persons_auroc", "brier_skill_within",
            "share_persons_better_than_own_rate", "wilcoxon_p_brier", "pp_auroc_median", "wilcoxon_p_auroc",
            "pooled_auroc", "persons", "r2_skill_vs_usual_within", "share_persons_better_than_usual", "wilcoxon_p",
            "pp_spearman_median"]
    print(S[[c for c in cols if c in S]].to_string())
    # figure: per-person AUROC fixed vs rolling labels, tomorrow target
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    t = S[(S.target == "hard day tomorrow")]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for i, met in enumerate(["pp_auroc_median", "brier_skill_within"]):
        piv = t.pivot_table(index=["dataset", "model"], columns="labels", values=met)
        piv.plot.barh(ax=ax[i], color=["#c4620f", "#2f4fd1"])
        ax[i].axvline(0.5 if i == 0 else 0, color="k", lw=0.8)
        ax[i].set_title(["Per-person AUROC (median)", "Brier skill vs own base rate"][i]); ax[i].set_ylabel("")
    fig.tight_layout(); fig.savefig(FIG / "phase4d_fixed_vs_rolling.png", dpi=150)


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    if arg == "summary":
        summary()
    elif arg == "all":
        for n in ["pmdata", "lifesnaps", "openmhc_hourly"]:
            run(n)
        summary()
    else:
        run(arg)
