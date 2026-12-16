"""Step 4b, stage 2: model comparison on synthetic v1.6 for Q1a (hard day tomorrow), Q1b (any hard day in the next 3 days)
and Q2 (illness check). SYNTHETIC data. Rules: docs/STEP4B_PLAN.md.
Splits: W0001-1400 + M0001-0700 train, W1401-1700 + M0701-0850 validation, W1701-2000 + M0851-1000 bench.
Hyper-parameters: small grids, 5-fold CV grouped by person on a 600-person train subsample. Model choice on validation (AUROC on
the 8 fixed days per person, as in v1.5); every model is also scored on the bench; the winner is the validation choice.
Metrics: AUROC (8 days + all days), PR-AUC, per-person AUROC median, Brier, calibration slope/intercept, app metric at a fixed
warning threshold (validation 80th percentile: precision, recall, F1, warnings per month), person-bootstrap CI of the bench gain
over the 'like today' rule (1,000 draws), results by sex and cycle status, TreeSHAP / coefficients for the winner.
Usage: python scripts/step4b_synth_models.py fixed|random|v1_7_fixed|v1_7_random [--task t1|any3|illness]
Output: reports/results/step4b_synth_<mode>.json and _table.csv, models/step4b/<mode>_<task>_winner.pkl
"""
import sys, json, time, argparse, pickle, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("--task", default=None)
ap.add_argument("--debug", action="store_true", help="every 10th person, results to *_debug files (code test only)"); a = ap.parse_args()
SRC = ROOT / "data" / "synthetic" / (a.mode if a.mode.startswith("v1_") else f"v1_6_{a.mode}"); RES = ROOT / "reports" / "results"; MOD = ROOT / "models" / "step4b"
MOD.mkdir(parents=True, exist_ok=True)
SETS = json.loads((RES / "step4b_feature_sets.json").read_text())
TASKS = {"t1": ("y_t1", ["full_v16", "full_v15", "watch", "checkin"]),
         "any3": ("y_any3", ["full_v16", "full_v15", "watch", "checkin"]),
         "illness": ("illness", ["watch", "full_v16"])}
t0 = time.time(); log = lambda *x: print(f"[{time.time()-t0:6.0f}s]", *x, flush=True)


def split(pid):
    n = int(pid[1:]); w = pid[0] == "W"
    if (w and n <= 1400) or (not w and n <= 700): return "train"
    if (w and n <= 1700) or (not w and n <= 850): return "val"
    return "bench"


def auc(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float); ok = ~np.isnan(y) & ~np.isnan(p)
    return float(roc_auc_score(y[ok], p[ok])) if ok.sum() > 10 and len(set(y[ok])) == 2 else np.nan


def per_person(d, p):
    v = [auc(g.y, p[g.index]) for _, g in d.groupby("person_id") if g.y.nunique() == 2]
    v = [x for x in v if not np.isnan(x)]; return float(np.median(v)) if v else np.nan


def calib(y, p):
    p = np.clip(p, 1e-4, 1 - 1e-4); lo = np.log(p / (1 - p)).reshape(-1, 1)
    m = LogisticRegression(C=1e6, max_iter=1000).fit(lo, y); return float(m.coef_[0][0]), float(m.intercept_[0])


def metrics(d, p, thr):
    p = pd.Series(p, index=d.index); pts = d.is_point & d.y.notna()
    y = d.y.to_numpy(); pv = p.to_numpy()
    flag = pv >= thr; tp = (flag & (y == 1)).sum(); prec = tp / max(flag.sum(), 1); rec = tp / max((y == 1).sum(), 1)
    slope, icpt = calib(y, pv)
    return {"auroc_points": auc(d.y[pts], p[pts]), "auroc_all": auc(y, pv), "pr_auc": float(average_precision_score(y, pv)),
            "base_rate": float(y.mean()), "per_person_auroc": per_person(d, p), "brier": float(brier_score_loss(y, np.clip(pv, 0, 1))),
            "calib_slope": slope, "calib_intercept": icpt, "precision": float(prec), "recall": float(rec),
            "f1": float(2 * prec * rec / max(prec + rec, 1e-9)), "warnings_per_month": float(flag.mean() * 30)}


def m_logistic(C): return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), LogisticRegression(C=C, max_iter=3000))
def m_mlp(alpha): return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                                       MLPClassifier(hidden_layer_sizes=(64, 32), alpha=alpha, early_stopping=True, max_iter=200, random_state=7))
def m_lgb(leaves, mcs): return lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=leaves, min_child_samples=mcs,
                                                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=7, verbose=-1)
GRID = {"logistic": [(m_logistic, (C,)) for C in (0.01, 0.1, 1.0)],
        "lightgbm": [(m_lgb, (l, m)) for l in (15, 31) for m in (50, 200)],
        "mlp": [(m_mlp, (al,)) for al in (1e-4, 1e-2)]}


def tune(kind, X, y, g):
    best = None
    for f, args in GRID[kind]:
        sc = np.mean([auc(y[te], f(*args).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]) for tr, te in GroupKFold(5).split(X, y, g)])
        if best is None or sc > best[2]: best = (f, args, sc)
    return best


def rule(d, task):
    if task == "illness":
        return (1 / (1 + np.exp(-(d.rhr_z.fillna(0) - 1.0)))).to_numpy()
    return d.bad_pct.fillna(d.hard_rate_past).fillna(0.2).to_numpy()


def weekday_cycle_baseline(F, task):
    """her own past rate of hard days on the same weekday and in the same cycle window as tomorrow (expanding, past only)"""
    if task == "illness":
        return None
    out = np.full(len(F), np.nan)
    for pid, g in F.groupby("person_id", sort=False):
        h = g.hard_today.to_numpy()
        dow = (np.round(np.arctan2(g.tom_dow_sin.to_numpy(), g.tom_dow_cos.to_numpy()) / (2 * np.pi) * 7).astype(int) % 7)
        win = np.select([g.tom_period_1_3 == 1, g.tom_days_4_8 == 1, g.tom_week_before == 1], [1, 2, 3], 0)
        sw, nw, sc, nc = {}, {}, {}, {}; r = np.full(len(g), np.nan)
        for i in range(len(g)):
            k1, k2 = dow[i], win[i]
            a = sw.get(k1, 0) / nw[k1] if nw.get(k1, 0) >= 3 else np.nan
            b = sc.get(k2, 0) / nc[k2] if nc.get(k2, 0) >= 3 else np.nan
            r[i] = np.nanmean([a, b]) if not (np.isnan(a) and np.isnan(b)) else np.nan
            if i >= 1 and not np.isnan(h[i]):                              # today's outcome becomes known: for day i, tomorrow's
                kd, kw = dow[i - 1], win[i - 1]                            # keys were those of day i-1's forecast
                sw[kd] = sw.get(kd, 0) + h[i]; nw[kd] = nw.get(kd, 0) + 1; sc[kw] = sc.get(kw, 0) + h[i]; nc[kw] = nc.get(kw, 0) + 1
        out[g.index] = r
    return pd.Series(out, index=F.index).fillna(F.hard_rate_past).fillna(0.2).to_numpy()


def boot_gain(d, p, q, n=1000, seed=0):
    rng = np.random.default_rng(seed); d = d.assign(p=p, q=q); ids = d.person_id.unique(); G = {k: v for k, v in d.groupby("person_id")}
    g = []
    for _ in range(n):
        s = pd.concat([G[i] for i in rng.choice(ids, len(ids))]); s = s[s.is_point]
        g.append(auc(s.y, s.p) - auc(s.y, s.q))
    g = np.array(g); g = g[~np.isnan(g)]; return [float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))]


def shap_top(model, X, cols, kind):
    if kind == "lightgbm":
        sv = model.predict_proba(X[:5000], pred_contrib=True) if False else model.booster_.predict(X[:5000], pred_contrib=True)
        imp = np.abs(sv[:, :-1]).mean(axis=0)
    elif kind == "logistic":
        lr = model.named_steps["logisticregression"]; imp = np.abs(lr.coef_[0][:len(cols)])
    else:
        return None
    s = pd.Series(imp, index=cols).sort_values(ascending=False)
    return {k: round(float(v), 4) for k, v in s.head(15).items()}


if __name__ == "__main__":
    F = pd.read_parquet(SRC / "features_4b.parquet").reset_index(drop=True)
    P = pd.read_parquet(SRC / "persons.parquet")[["person_id", "sex", "cycle_status"]]
    F = F.merge(P, on="person_id", how="left"); F["split"] = F.person_id.map(split)
    DBG = "_debug" if a.debug else ""
    if a.debug:
        F = F[F.person_id.str[1:].astype(int) % 10 == 0].reset_index(drop=True)
    out_f = RES / f"step4b_synth_{a.mode}{DBG}.json"; OUT = json.loads(out_f.read_text()) if out_f.exists() else {}
    rows = []
    for task, (ycol, setnames) in TASKS.items():
        if a.task and task != a.task: continue
        D = F[F[ycol].notna()].copy(); D["y"] = D[ycol].astype(int)
        tr, va, be = (D[D.split == s] for s in ("train", "val", "bench"))
        sub_ids = pd.Series(tr.person_id.unique()).sample(min(600, tr.person_id.nunique()), random_state=7); trs = tr[tr.person_id.isin(sub_ids)]
        res = {"rows": {k: len(v) for k, v in [("train", tr), ("val", va), ("bench", be)]}, "models": {}}
        wcb = weekday_cycle_baseline(F, task)
        base = {"rule": rule(F, task)}
        if wcb is not None: base["weekday_cycle"] = wcb
        thr_cache = {}
        for bname, b in base.items():
            bs = pd.Series(b, index=F.index); thr = np.percentile(bs[va.index], 80)
            res["models"][bname] = {"val": metrics(va, bs[va.index].to_numpy(), thr), "bench": metrics(be, bs[be.index].to_numpy(), thr)}
            log(task, bname, "val", round(res["models"][bname]["val"]["auroc_points"], 4))
        fitted = {}
        for sname in setnames:
            cols = SETS[sname]
            Xs, ys, gs = trs[cols].to_numpy(float), trs.y.to_numpy(), trs.person_id.to_numpy()
            for kind in GRID:
                f, args, cv = tune(kind, Xs, ys, gs)
                m = f(*args).fit(tr[cols].to_numpy(float), tr.y.to_numpy())
                pv, pb = m.predict_proba(va[cols].to_numpy(float))[:, 1], m.predict_proba(be[cols].to_numpy(float))[:, 1]
                thr = np.percentile(pv, 80); key = f"{kind}|{sname}"
                res["models"][key] = {"params": [str(x) for x in args], "cv_auroc": round(cv, 4),
                                      "val": metrics(va, pv, thr), "bench": metrics(be, pb, thr)}
                fitted[key] = (m, cols, kind, pb)
                log(task, key, "cv", round(cv, 4), "val", round(res["models"][key]["val"]["auroc_points"], 4))
        win = max([k for k in res["models"] if "|" in k], key=lambda k: res["models"][k]["val"]["auroc_points"])
        m, cols, kind, pb = fitted[win]; res["winner"] = win
        rb = rule(be, task)
        res["winner_bench_gain_vs_rule_ci95"] = boot_gain(be, pb, rb, n=50 if a.debug else 1000)
        bb = be.assign(p=pb)
        res["winner_bench_by_group"] = {f"{c}={v}": {"auroc_all": auc(g.y, g.p), "people": int(g.person_id.nunique())}
                                        for c in ("sex", "cycle_status") for v, g in bb.groupby(c)}
        res["winner_explanation_top15"] = shap_top(m, be[cols].to_numpy(float), cols, kind)
        pickle.dump({"model": m, "cols": cols, "task": task, "mode": a.mode}, open(MOD / f"{a.mode}_{task}_winner{DBG}.pkl", "wb"))
        OUT[task] = res; out_f.write_text(json.dumps(OUT, indent=1, default=float))
        for k, v in res["models"].items():
            rows.append({"task": task, "model": k, **{f"val_{x}": v["val"][x] for x in ("auroc_points", "per_person_auroc", "pr_auc")},
                         **{f"bench_{x}": v["bench"][x] for x in ("auroc_points", "auroc_all", "per_person_auroc", "pr_auc", "brier",
                                                                   "calib_slope", "precision", "recall", "f1", "warnings_per_month")}})
        log(task, "winner", win, "bench", round(res["models"][win]["bench"]["auroc_points"], 4), "gain CI", res["winner_bench_gain_vs_rule_ci95"])
    tab = RES / f"step4b_synth_{a.mode}{DBG}_table.csv"
    old = pd.read_csv(tab) if tab.exists() else pd.DataFrame()
    if len(old) and a.task: old = old[old.task != a.task]
    pd.concat([old, pd.DataFrame(rows)], ignore_index=True).round(4).to_csv(tab, index=False)
    log("done")
