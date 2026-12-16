"""Phase 23: train and compare models for the four benchmark questions on synthetic data (frozen generator v1.5).

Women 1-1,400 train (hyper-parameters tuned with 5-fold cross-validation grouped by woman), 1,401-1,700 validation
(model choice), 1,701-2,000 benchmark (scored once, same scoring rules as the agent pack's score.py).
Q1 hard day tomorrow (primary target: hard_rated = her own ratings tomorrow; secondary: hard_true = hidden state)
Q2 personal cycle pattern; Q3 ill today; Q4 PMDD flag.
Usage: python scripts/phase23_models.py data/synthetic/v1_5 [--fast] [--reuse results.json]
Outputs: reports/results/phase23_<version>_*.{json,csv}; answers in reports/answers/<version>/ (agent answer format).
All inputs are SYNTHETIC.
"""
import sys, json, time, argparse, warnings
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb, xgboost as xgb, optuna
from bw.model.features import daily_features, feature_sets, woman_features, ITEMS, _cycle_from_log
from bw import cycle_pattern as CP

warnings.filterwarnings("ignore"); optuna.logging.set_verbosity(optuna.logging.WARNING)
ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("--fast", action="store_true")
ap.add_argument("--reuse", default=None, help="hyper-parameters from an earlier run (no re-tuning)")
ap.add_argument("--debug", action="store_true")
a = ap.parse_args()
SRC = Path(a.src); VER = SRC.name
RES = HERE.parent / "reports" / "results"
ANS = HERE.parent / "reports" / "answers" / ("_debug" if a.debug else VER); ANS.mkdir(parents=True, exist_ok=True)   # test runs never touch real answers
TRAIN = [f"W{i:04d}" for i in range(1, 1401)]; VAL = [f"W{i:04d}" for i in range(1401, 1701)]; BENCH = [f"W{i:04d}" for i in range(1701, 2001)]
POINTS = list(range(60, 180, 15))
if a.debug:
    TRAIN, VAL, BENCH = TRAIN[:150], VAL[:80], BENCH[:80]
N_TRIALS = 2 if a.debug else (8 if a.fast else 30)
REUSE = json.load(open(a.reuse))["params"] if a.reuse else {}
t0 = time.time(); log = lambda *x: print(f"[{time.time()-t0:6.0f}s]", *x, flush=True)

P = pd.read_parquet(SRC / "persons.parquet"); D = pd.read_parquet(SRC / "daily.parquet"); R = pd.read_parquet(SRC / "truth.parquet")
cache = SRC / "features_daily.parquet"
if cache.exists():
    F = pd.read_parquet(cache)
else:
    F = daily_features(P, D); F.to_parquet(cache, index=False)
log("features", F.shape)
R = R.sort_values(["person_id", "day"])
R["y_rated_next"] = R.groupby("person_id")["hard_rated"].shift(-1)
R["y_true_next"] = R.groupby("person_id")["hard_true"].shift(-1)
F = F.merge(R[["person_id", "day", "y_rated_next", "y_true_next", "illness"]], on=["person_id", "day"])
F["is_point"] = F.day.isin(POINTS)
FS = feature_sets(F)
assert not {"illness", "is_point", "y", "y_true", "y_rated_next", "y_true_next", "hard_rated", "hard_true"} & set(FS["full"] + FS["transfer"]), "label leak"
grp = lambda d: d.person_id.str[1:].astype(int)


def auc(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float); ok = ~np.isnan(y) & ~np.isnan(p)
    return float(roc_auc_score(y[ok], p[ok])) if ok.sum() > 10 and len(set(y[ok])) == 2 else np.nan


def per_woman_auc(d, ycol, pcol):
    v = [auc(g[ycol], g[pcol]) for _, g in d.groupby("person_id")]
    v = [x for x in v if not np.isnan(x)]
    return float(np.median(v)) if v else np.nan


def evaluate(d, p, ycol):
    d = d.assign(p=p)
    pts = d[d.is_point]
    return {"auroc_points": round(auc(pts[ycol], pts.p), 4), "auroc_all_days": round(auc(d[ycol], d.p), 4),
            "per_woman_auroc_median": round(per_woman_auc(d, ycol, "p"), 4),
            "brier_points": round(float(brier_score_loss(pts[ycol].dropna(), pts.loc[pts[ycol].notna(), "p"].clip(0, 1))), 4)}


# ------------------------------------------------------------------ model zoo
def m_logistic(C):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), LogisticRegression(C=C, max_iter=2000))


def tune_logistic(X, y, g, key=None):
    if key in REUSE:
        return REUSE[key]
    best = None
    for C in ([0.01, 1.0] if a.debug else [0.001, 0.01, 0.1, 1.0, 10.0]):
        s = np.mean([auc(y.iloc[te], m_logistic(C).fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[te])[:, 1])
                     for tr, te in GroupKFold(5).split(X, y, g)])
        if best is None or s > best[1]:
            best = (C, s)
    return {"C": best[0], "cv_auroc": round(best[1], 4)}


def tune_lgb(X, y, g, key):
    if key in REUSE:
        return REUSE[key]
    folds = list(GroupKFold(5).split(X, y, g))

    def obj(tr):
        prm = dict(objective="binary", verbosity=-1, n_jobs=2, learning_rate=tr.suggest_float("lr", 0.01, 0.1, log=True),
                   num_leaves=tr.suggest_int("leaves", 7, 63), min_child_samples=tr.suggest_int("min_child", 20, 400, log=True),
                   feature_fraction=tr.suggest_float("ff", 0.4, 1.0), bagging_fraction=tr.suggest_float("bf", 0.5, 1.0), bagging_freq=1,
                   lambda_l2=tr.suggest_float("l2", 1e-3, 30, log=True))
        sc, its = [], []
        for trn, te in folds:
            ds = lgb.Dataset(X.iloc[trn], y.iloc[trn]); dv = lgb.Dataset(X.iloc[te], y.iloc[te])
            b = lgb.train(prm, ds, 2000, valid_sets=[dv], callbacks=[lgb.early_stopping(50, verbose=False)])
            sc.append(auc(y.iloc[te], b.predict(X.iloc[te], num_iteration=b.best_iteration))); its.append(b.best_iteration)
        tr.set_user_attr("iters", int(np.mean(its)))
        return np.mean(sc)
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=7)); st.optimize(obj, n_trials=N_TRIALS)
    p = st.best_params
    return {"params": dict(objective="binary", verbosity=-1, n_jobs=2, learning_rate=p["lr"], num_leaves=p["leaves"],
                           min_child_samples=p["min_child"], feature_fraction=p["ff"], bagging_fraction=p["bf"], bagging_freq=1,
                           lambda_l2=p["l2"]), "iters": st.best_trial.user_attrs["iters"], "cv_auroc": round(st.best_value, 4)}


def fit_lgb(cfg, X, y):
    return lgb.train(cfg["params"], lgb.Dataset(X, y), max(cfg["iters"], 50))


def tune_xgb(X, y, g, key):
    if key in REUSE:
        return REUSE[key]
    folds = list(GroupKFold(5).split(X, y, g))

    def obj(tr):
        prm = dict(objective="binary:logistic", eval_metric="auc", nthread=2, tree_method="hist",
                   eta=tr.suggest_float("eta", 0.01, 0.1, log=True), max_depth=tr.suggest_int("depth", 2, 8),
                   min_child_weight=tr.suggest_float("mcw", 1, 100, log=True), subsample=tr.suggest_float("sub", 0.5, 1.0),
                   colsample_bytree=tr.suggest_float("col", 0.4, 1.0), reg_lambda=tr.suggest_float("lam", 1e-2, 30, log=True))
        sc, its = [], []
        for trn, te in folds:
            dt = xgb.DMatrix(X.iloc[trn], y.iloc[trn]); dv = xgb.DMatrix(X.iloc[te], y.iloc[te])
            b = xgb.train(prm, dt, 2000, evals=[(dv, "v")], early_stopping_rounds=50, verbose_eval=False)
            sc.append(b.best_score); its.append(b.best_iteration + 1)
        tr.set_user_attr("iters", int(np.mean(its)))
        return np.mean(sc)
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=7)); st.optimize(obj, n_trials=max(N_TRIALS // 2, 6))
    p = st.best_params
    return {"params": dict(objective="binary:logistic", nthread=2, tree_method="hist", eta=p["eta"], max_depth=p["depth"],
                           min_child_weight=p["mcw"], subsample=p["sub"], colsample_bytree=p["col"], reg_lambda=p["lam"]),
            "iters": st.best_trial.user_attrs["iters"], "cv_auroc": round(st.best_value, 4)}


def tune_simple(name, make, grid, X, y, g):
    if name in REUSE:
        return REUSE[name]
    best = None
    for kw in grid:
        s = np.mean([auc(y.iloc[te], make(**kw).fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[te])[:, 1])
                     for tr, te in GroupKFold(3).split(X, y, g)])
        if best is None or s > best[1]:
            best = (kw, s)
    return {"kw": best[0], "cv_auroc": round(best[1], 4)}


def mk_hgb(**kw):
    return HistGradientBoostingClassifier(max_iter=400, early_stopping=True, random_state=7, **kw)


def mk_et(**kw):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), ExtraTreesClassifier(n_estimators=300, n_jobs=2, random_state=7, **kw))


def mk_mlp(**kw):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         MLPClassifier(max_iter=200, early_stopping=True, random_state=7, **kw))


# ------------------------------------------------------------------ GRU on the last 28 days
SEQ = ["bad_z", "hard_today", "checked_today", "rhr_z", "hrv_sdnn_z", "sleep_min_z", "sleep_onset_h_z", "sleep_eff_z", "steps_z",
       "wrist_temp_delta_z", "worn", "tom_week_before", "tom_period_1_3", "tom_days_4_8", "tom_window_profile_z", "tom_weekend",
       "pain", "hard_self", "overwhelm_z"] + [f"{i}_z" for i in ITEMS]


def seq_tensor(d, L=28):
    """for each row: the previous L days (incl. today) of SEQ features, NaN -> 0 plus a mask channel."""
    out = np.zeros((len(d), L, len(SEQ) * 2), np.float32)
    pos = 0
    for pid, g in d.groupby("person_id", sort=False):
        x = g[SEQ].to_numpy(np.float32); m = (~np.isnan(x)).astype(np.float32); x = np.nan_to_num(x)
        xm = np.concatenate([x, m], 1)
        pad = np.zeros((L - 1, xm.shape[1]), np.float32); xm = np.concatenate([pad, xm], 0)
        for i in range(len(g)):
            out[pos + i] = xm[i:i + L]
        pos += len(g)
    return out


def run_gru(dtr, dva, dbe, ycol, epochs=12):
    epochs = 2 if a.debug else epochs
    import torch, torch.nn as nn
    torch.manual_seed(7); torch.set_num_threads(2)
    tr_ids = dtr.person_id.unique(); rng = np.random.default_rng(7); es_ids = set(rng.choice(tr_ids, len(tr_ids) // 10, replace=False))
    Xtr = seq_tensor(dtr); ytr = dtr[ycol].to_numpy(np.float32)
    lab = ~np.isnan(ytr); es = dtr.person_id.isin(es_ids).to_numpy()

    class Net(nn.Module):
        def __init__(s, c):
            super().__init__(); s.g = nn.GRU(c, 48, batch_first=True); s.h = nn.Sequential(nn.Dropout(0.2), nn.Linear(48, 1))
        def forward(s, x):
            o, _ = s.g(x); return s.h(o[:, -1]).squeeze(-1)
    net = Net(Xtr.shape[2]); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4); lossf = nn.BCEWithLogitsLoss()
    itr = np.where(lab & ~es)[0]; ies = np.where(lab & es)[0]
    best, best_state, bad_ep = -1, None, 0
    for ep in range(epochs):
        net.train(); rng.shuffle(itr)
        for b in range(0, len(itr), 512):
            ix = itr[b:b + 512]
            opt.zero_grad(); l = lossf(net(torch.from_numpy(Xtr[ix])), torch.from_numpy(ytr[ix])); l.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            pe = torch.sigmoid(net(torch.from_numpy(Xtr[ies]))).numpy()
        s = auc(ytr[ies], pe)
        if s > best:
            best, best_state, bad_ep = s, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad_ep += 1
            if bad_ep >= 3:
                break
    net.load_state_dict(best_state); net.eval()
    pred = lambda d: torch.sigmoid(net(torch.from_numpy(seq_tensor(d)))).detach().numpy()
    with torch.no_grad():
        return pred(dva), pred(dbe), {"early_stop_auroc": round(best, 4), "epochs_run": ep + 1}


# ------------------------------------------------------------------ Q1 and Q3
def run_daily_question(name, ycol, sets, extra_targets=()):
    tr = F[F.person_id.isin(TRAIN) & (F.day >= 29)]; va = F[F.person_id.isin(VAL)]; be = F[F.person_id.isin(BENCH)]
    trl = tr[tr[ycol].notna()]
    out, preds_va, preds_be, params = {}, {}, {}, {}

    def record(model, pv, pb):
        preds_va[model] = pv; preds_be[model] = pb
        out[model] = {"val": evaluate(va, pv, ycol), "bench": evaluate(be, pb, ycol)}
        for t in extra_targets:
            out[model][f"bench_vs_{t}"] = evaluate(be, pb, t)
        log(name, model, "val", out[model]["val"]["auroc_points"], "bench", out[model]["bench"]["auroc_points"])
    # rule baselines
    if name == "q1":
        rule = lambda d: d.bad_pct.fillna(d.hard_rate_past).fillna(0.2).to_numpy()
    else:
        rule = lambda d: (1 / (1 + np.exp(-(d.rhr_z.fillna(0) - 1.5)))).to_numpy()
    record("rule", rule(va), rule(be))
    for fs in sets:
        cols = FS[fs] if name == "q1" else [c for c in FS["full"] if c.split("_z")[0] in
                                            ("rhr", "hrv_sdnn", "sleep_min", "sleep_onset_h", "sleep_eff", "steps", "active_min", "wrist_temp_delta")
                                            or c in ("worn", "checked_today", "pain", "bad_z", "bad_z_mean3", "tom_weekend")]
        X, y, g = trl[cols], trl[ycol].astype(int), grp(trl)
        k = f"{name}_{fs}"
        params[f"{k}_logistic"] = cfg = tune_logistic(X, y, g, f"{k}_logistic")
        m = m_logistic(cfg["C"]).fit(X, y); record(f"logistic_{fs}", m.predict_proba(va[cols])[:, 1], m.predict_proba(be[cols])[:, 1])
        params[f"{k}_lgb"] = cfg = tune_lgb(X, y, g, f"{k}_lgb")
        b = fit_lgb(cfg, X, y); record(f"lightgbm_{fs}", b.predict(va[cols]), b.predict(be[cols]))
        if fs == "full" or name == "q3":
            params[f"{k}_xgb"] = cfg = tune_xgb(X, y, g, f"{k}_xgb")
            bx = xgb.train(cfg["params"], xgb.DMatrix(X, y), max(cfg["iters"], 50))
            record(f"xgboost_{fs}", bx.predict(xgb.DMatrix(va[cols])), bx.predict(xgb.DMatrix(be[cols])))
            params[f"{k}_hgb"] = cfg = tune_simple(f"{k}_hgb", mk_hgb, [{"learning_rate": lr, "max_leaf_nodes": l, "l2_regularization": 1.0}
                                                                         for lr in (0.03, 0.08) for l in (15, 31)], X, y, g)
            m = mk_hgb(**cfg["kw"]).fit(X, y); record(f"histgb_{fs}", m.predict_proba(va[cols])[:, 1], m.predict_proba(be[cols])[:, 1])
            params[f"{k}_et"] = cfg = tune_simple(f"{k}_et", mk_et, [{"min_samples_leaf": s, "max_features": mf} for s in (20, 80) for mf in (0.3, 0.6)], X, y, g)
            m = mk_et(**cfg["kw"]).fit(X, y); record(f"extratrees_{fs}", m.predict_proba(va[cols])[:, 1], m.predict_proba(be[cols])[:, 1])
            params[f"{k}_mlp"] = cfg = tune_simple(f"{k}_mlp", mk_mlp, [{"hidden_layer_sizes": h, "alpha": al} for h in ((64,), (64, 32)) for al in (1e-3, 1e-2)], X, y, g)
            m = mk_mlp(**cfg["kw"]).fit(X, y); record(f"mlp_{fs}", m.predict_proba(va[cols])[:, 1], m.predict_proba(be[cols])[:, 1])
    if name == "q1":
        pv, pb, info = run_gru(F[F.person_id.isin(TRAIN)], va, be, ycol); params["q1_gru"] = info; record("gru_seq28", pv, pb)
    # ensemble of the 3 best on validation (chosen on validation only)
    top = sorted([m for m in out if m != "rule"], key=lambda m: -out[m]["val"]["auroc_points"])[:3]
    rk = lambda arrs: np.mean([pd.Series(x).rank(pct=True).to_numpy() for x in arrs], 0)
    record("ensemble_top3", rk([preds_va[m] for m in top]), rk([preds_be[m] for m in top]))
    out["ensemble_top3"]["members"] = top
    best = max(out, key=lambda m: out[m]["val"]["auroc_points"])
    return out, best, preds_be[best], params


log("Q1 hard day tomorrow (target: her own ratings tomorrow)")
q1, q1_best, q1_pred, prm1 = run_daily_question("q1", "y_rated_next", ["full", "transfer"], extra_targets=("y_true_next",))
log("Q3 ill today")
q3, q3_best, q3_pred, prm3 = run_daily_question("q3", "illness", ["full"])

# by ADHD group, best Q1 model, benchmark women
be = F[F.person_id.isin(BENCH)].assign(p=q1_pred)
q1_groups = {f"adhd_{k}": evaluate(g, g.p.to_numpy(), "y_rated_next") for k, g in be.groupby("adhd")}

# ------------------------------------------------------------------ Q2 and Q4 (one answer per woman)
log("Q2/Q4 women features + engine pattern test")
pat_cache = SRC / "pattern_results.parquet"
if pat_cache.exists():
    PR = pd.read_parquet(pat_cache)
else:
    rows = []
    for pid, g in D.groupby("person_id", sort=False):
        g = g.sort_values("day").reset_index(drop=True)
        _, _, _, starts = _cycle_from_log(g.bleeding)
        r = {"person_id": pid, "pat_available": 0, "pat_found": 0, "pat_p": np.nan, "pat_diff": np.nan, "pat_window": None}
        if len(starts) >= 3:
            res = CP.personal_pattern(-g[ITEMS].mean(axis=1), CP.cycle_frame(pd.Series(pd.to_datetime(g.date)), [g.date.iloc[s] for s in starts]), n_perm=300)
            if res.get("available"):
                r.update(pat_available=1, pat_found=int(res["pattern_found"]), pat_p=res["p"], pat_diff=res["difference_sd"],
                         pat_window=res.get("hardest_window") or max(res["by_window_sd"], key=res["by_window_sd"].get))
        rows.append(r)
    PR = pd.DataFrame(rows); PR.to_parquet(pat_cache, index=False)
W = woman_features(P, D, PR).merge(P[["person_id", "cyclical_responder", "responder_window", "pmdd"]], on="person_id")
MAPW = {CP.WINDOWS[1]: "period_1_3", CP.WINDOWS[0]: "week_before", CP.WINDOWS[2]: "days_4_8"}
W["pat_window_code"] = W.pat_window.map(MAPW)
WCOLS = ["n_cycles", "n_rated", "z_period_1_3", "z_days_4_8", "z_week_before", "z_rest", "wb_consistency", "period_consistency", "z_range",
         "adhd", "medicated", "asrs18_total", "wurs_total", "pat_available", "pat_found", "pat_p", "pat_diff"]
Wn = W[W.natural == 1]
wtr, wva, wbe = Wn[Wn.person_id.isin(TRAIN)], Wn[Wn.person_id.isin(VAL)], Wn[Wn.person_id.isin(BENCH)]


def q2_score(d, flag, window):
    resp = d.cyclical_responder == 1; non = (d.cyclical_responder == 0) & (d.pmdd == 0)
    hit = resp & (flag == 1)
    return {"found_in_responders": round(float(flag[resp].mean()), 3), "false_finds": round(float(flag[non].mean()), 3),
            "right_window_when_found": round(float((window[hit] == d.responder_window[hit]).mean()), 3) if hit.sum() else None,
            "n_responders": int(resp.sum()), "n_no_pattern_no_pmdd": int(non.sum())}


q2 = {}
for nm, d in [("val", wva), ("bench", wbe)]:
    q2.setdefault("engine_test", {})[nm] = q2_score(d, d.pat_found.fillna(0).astype(int), d.pat_window_code)
# model: probability of a pattern; threshold chosen on training women so that false finds stay <= 2.5%
Xw, yw = wtr[WCOLS], wtr.cyclical_responder
cfgw = tune_logistic(Xw, yw, grp(wtr)); mw = m_logistic(cfgw["C"]).fit(Xw, yw)
oof = np.zeros(len(wtr))
for trn, te in GroupKFold(5).split(Xw, yw, grp(wtr)):
    oof[te] = m_logistic(cfgw["C"]).fit(Xw.iloc[trn], yw.iloc[trn]).predict_proba(Xw.iloc[te])[:, 1]
non_tr = ((wtr.cyclical_responder == 0) & (wtr.pmdd == 0)).to_numpy()
thr = float(np.quantile(oof[non_tr], 0.975))
for nm, d in [("val", wva), ("bench", wbe)]:
    pr = mw.predict_proba(d[WCOLS])[:, 1]; flag = (pr > thr).astype(int)
    win = d[["z_period_1_3", "z_days_4_8", "z_week_before"]].fillna(-np.inf).idxmax(axis=1).str[2:]   # a woman with no logged windows has no window
    q2.setdefault("model_logistic", {})[nm] = q2_score(d, pd.Series(flag, index=d.index), win.where(d.pat_window_code.isna(), d.pat_window_code))
q2["model_logistic"]["threshold"] = round(thr, 4); q2["model_logistic"]["C"] = cfgw["C"]
log("Q2", json.dumps({k: v.get("bench") for k, v in q2.items()}))

q4 = {}
yp = wtr.pmdd
for mname, mk in [("logistic", None), ("lightgbm", "lgb")]:
    if mk is None:
        cfg = tune_logistic(wtr[WCOLS], yp, grp(wtr)); m = m_logistic(cfg["C"]).fit(wtr[WCOLS], yp)
        pv, pb = m.predict_proba(wva[WCOLS])[:, 1], m.predict_proba(wbe[WCOLS])[:, 1]
    else:
        cfg = dict(params=dict(objective="binary", verbosity=-1, n_jobs=2, learning_rate=0.03, num_leaves=7, min_child_samples=20), iters=300)
        b = fit_lgb(cfg, wtr[WCOLS], yp); pv, pb = b.predict(wva[WCOLS]), b.predict(wbe[WCOLS])
    q4[mname] = {"val_auroc": round(auc(wva.pmdd, pv), 4), "bench_auroc": round(auc(wbe.pmdd, pb), 4)}
    q4[mname + "_pred"] = pb
rule4 = lambda d: d.z_week_before.fillna(0) * d.wb_consistency.fillna(0.5)
q4["rule_week_before"] = {"val_auroc": round(auc(wva.pmdd, rule4(wva)), 4), "bench_auroc": round(auc(wbe.pmdd, rule4(wbe)), 4)}
q4_best = max(["logistic", "lightgbm", "rule_week_before"], key=lambda m: q4[m]["val_auroc"])
q4_pred = q4.pop("logistic_pred") if q4_best == "logistic" else (q4.pop("lightgbm_pred") if q4_best == "lightgbm" else rule4(wbe).to_numpy())
q4.pop("logistic_pred", None); q4.pop("lightgbm_pred", None)
log("Q4", q4)

# ------------------------------------------------------------------ answers in the agent format (benchmark women) + save
pts = F[F.person_id.isin(BENCH) & F.is_point][["person_id", "day"]]
bq1 = F[F.person_id.isin(BENCH)][["person_id", "day"]].assign(p_hard_tomorrow=q1_pred).merge(pts)
bq1.assign(reason=f"model {q1_best}").to_csv(ANS / "q1_hard_tomorrow.csv", index=False)
bq3 = F[F.person_id.isin(BENCH)][["person_id", "day"]].assign(p_ill_today=q3_pred).merge(pts)
bq3.assign(reason=f"model {q3_best}").to_csv(ANS / "q3_ill_today.csv", index=False)
allb = W[W.person_id.isin(BENCH)][["person_id"]].merge(wbe[["person_id"]].assign(
    has_cycle_pattern=(mw.predict_proba(wbe[WCOLS])[:, 1] > thr).astype(int),
    window=wbe[["z_period_1_3", "z_days_4_8", "z_week_before"]].idxmax(axis=1).str[2:].where(wbe.pat_window_code.isna(), wbe.pat_window_code)), how="left")
allb["has_cycle_pattern"] = allb.has_cycle_pattern.fillna(0).astype(int); allb["window"] = allb.window.where(allb.has_cycle_pattern == 1, "none")
allb.assign(reason="model logistic on window profile + engine test").to_csv(ANS / "q2_cycle_pattern.csv", index=False)
W[W.person_id.isin(BENCH)][["person_id"]].merge(wbe[["person_id"]].assign(p_pmdd=q4_pred), how="left").fillna({"p_pmdd": 0}).assign(
    reason=f"model {q4_best}").to_csv(ANS / "q4_pmdd_flag.csv", index=False)

summary = {"version": VER, "n_trials": N_TRIALS, "q1": q1, "q1_best_on_validation": q1_best, "q1_by_adhd_bench": q1_groups,
           "q3": q3, "q3_best_on_validation": q3_best, "q2": q2, "q4": q4, "q4_best_on_validation": q4_best,
           "params": {**prm1, **prm3}, "minutes": round((time.time() - t0) / 60, 1)}
(RES / f"phase23_{VER}{'_debug' if a.debug else ''}.json").write_text(json.dumps(summary, indent=1, default=lambda o: o if not isinstance(o, np.generic) else o.item()))
log("done", q1_best, q3_best, q4_best)
