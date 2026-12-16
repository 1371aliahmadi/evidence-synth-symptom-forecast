"""Phase 25 (gap review, step 1): current leaderboard models against our earlier models, same features, same scoring.

Models (all on the TRANSFER features, the inputs every real dataset has):
  tabiclv2, kumo_tabular        tabular foundation models via NVIDIA structured-data-models (open licences)
  tabpfn_v2, tabpfn_v3          TabPFN (v2: Apache 2.0 + attribution; v3: research-only licence, used as a reference)
  autogluon                     AutoGluon Tabular, best_quality preset with a time limit, bagging grouped by person
  minirocket                    MiniRocket features of the last 28 days + logistic regression (modern replacement for the GRU)
  ebm                           Explainable Boosting Machine
  lightgbm                      our earlier model (frozen phase-23 settings), as the reference
  hyb_stack                     hybrid: mean rank of tabiclv2, kumo_tabular, lightgbm, minirocket (fixed, not selected)
  hyb_icl_rocket                hybrid: transfer features + 16 principal components of the MiniRocket features -> TabICLv2
Baselines: rule (her percentile today), persist (today's hard-day flag), weekday (her past hard-day share on tomorrow's
weekday, else her overall share).
No model is tuned on the test data; foundation models run with default settings.

Where it runs: on Ali's computer (real data never leaves it; GPU used when available). Only aggregate scores are written
to reports/results/phase25_*.json. Every finished piece is cached, so a stopped run resumes where it stopped.

Usage (from brain_weather/):
  python scripts/phase25_newmodels.py --smoke          about 5 min: every model on a small slice; checks installs and downloads
  python scripts/phase25_newmodels.py                  full run: real data (6 datasets) and synthetic V0
  python scripts/phase25_newmodels.py --only real|synth
  add --tabpfn-v3 to include TabPFN v3 (research licence; log in once at ux.priorlabs.ai first)
Test options (cloud): --random-weights (untrained foundation models, to test code paths), --cache DIR, --no-tabpfn
"""
import sys, os, json, time, argparse, warnings, traceback
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true"); ap.add_argument("--only", default="all")
ap.add_argument("--random-weights", action="store_true"); ap.add_argument("--cache", default=None)
ap.add_argument("--no-tabpfn", action="store_true"); ap.add_argument("--no-autogluon", action="store_true")
ap.add_argument("--tabpfn-v3", action="store_true", help="also TabPFN v3 (needs a Prior Labs login + licence)")
ap.add_argument("--ag-time", type=int, default=300, help="AutoGluon seconds per fit")
A = ap.parse_args()

import torch, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from bw.model.transfer import transfer_features, add_target, synth_common, COLS as FEATS
from bw.model import gru_numpy as GN

DEV = "cuda" if torch.cuda.is_available() else "cpu"
t0 = time.time(); log = lambda *x: print(f"[{time.time()-t0:6.0f}s]", *x, flush=True)
CA = Path(A.cache) if A.cache else ROOT / "data/interim" / "phase24"           # real-data features from phase 24 (local only)
OUT = ROOT / "data/interim" / ("phase25_smoke" if A.smoke else "phase25"); OUT.mkdir(parents=True, exist_ok=True)
RES = ROOT / "reports" / "results"; RES.mkdir(parents=True, exist_ok=True)
SYN = ROOT / "data/synthetic" / "v1_5"
PRM = json.load(open(ROOT / "models" / "final" / "params_v1_5.json"))["params"]
NAMES = ["pmdata", "lifesnaps", "ifh", "openmhc_hourly", "femstate", "relax"]
CTX_FM, CTX_PFN = (2000, 1000) if A.smoke else (20000, 10000)                # context rows for in-context models
STATUS = {}                                                                     # model -> "ok" | error text
RNG = np.random.default_rng(11)
log("device", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "")


# ------------------------------------------------------------------ helpers
def auc(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float); ok = ~np.isnan(y) & ~np.isnan(p)
    return float(roc_auc_score(y[ok], p[ok])) if ok.sum() > 10 and len(set(y[ok])) == 2 else np.nan


def cap_people(d, n, seed=7):
    """keep whole people, in random order, until about n rows"""
    if len(d) <= n:
        return d
    ids = d.person_id.unique(); np.random.default_rng(seed).shuffle(ids)
    cnt = d.groupby("person_id").size().reindex(ids).cumsum()
    return d[d.person_id.isin(cnt[cnt <= n].index)]


def rank(x):
    return pd.Series(x).rank(pct=True).to_numpy()


# ------------------------------------------------------------------ models: fit on (X, y[, groups]) -> predict P(y=1) for X_test
def m_lightgbm(Xtr, ytr, Xte, **k):
    if k.get("woman"):                                   # one row per woman: the phase-23 Q2/Q4 settings
        c = dict(params=dict(objective="binary", verbosity=-1, learning_rate=0.03, num_leaves=7, min_child_samples=20), iters=300)
    else:
        c = PRM["q1_transfer_lgb"]
    return lgb.train(c["params"], lgb.Dataset(Xtr, ytr), c["iters"]).predict(Xte)


def m_ebm(Xtr, ytr, Xte, **k):
    from interpret.glassbox import ExplainableBoostingClassifier
    if len(Xtr) > 60000:
        ix = Xtr.sample(60000, random_state=7).index; Xtr, ytr = Xtr.loc[ix], ytr.loc[ix]
    return ExplainableBoostingClassifier(random_state=7, n_jobs=-1).fit(Xtr, ytr).predict_proba(Xte)[:, 1]


def _sdm(model_name, Xtr, ytr, Xte, **k):
    import sdm
    kw = {"size": "medium"} if model_name == "KumoTabular" else {}   # large (215M) does not fit 8 GB with big contexts
    m = getattr(sdm.models, model_name)(pretrained=not A.random_weights, device=DEV, **kw)
    Xtr = Xtr.astype("float32"); Xte = Xte.astype("float32")
    tr = pd.concat([Xtr.reset_index(drop=True), pd.Series(ytr.to_numpy().astype(int), name="target")], axis=1)
    st = sdm.infer_stypes(tr, overrides={"target": "categorical"})
    ttr = sdm.TableTensor.from_pandas(df=tr, stypes=st, device=DEV)
    out = []
    for b in range(0, len(Xte), 4096):                                      # query in batches to keep GPU memory low
        q = Xte.iloc[b:b + 4096].reset_index(drop=True).assign(target=0)
        tq = sdm.TableTensor.from_pandas(df=q, stypes=st, device=DEV)
        with torch.no_grad():
            r = m(x_context=ttr.drop_columns("target"), y_context=ttr[:, "target"], x_query=tq.drop_columns("target"),
                  num_estimators=4).to_pandas()
        col = [c for c in r.columns if str(c) in ("1", "1.0")][0]
        out.append(r[col].to_numpy(float))
    del m; torch.cuda.empty_cache() if DEV == "cuda" else None
    return np.concatenate(out)


def m_tabiclv2(Xtr, ytr, Xte, **k):
    return _sdm("TabICLv2", Xtr, ytr, Xte)


def m_kumo(Xtr, ytr, Xte, **k):
    return _sdm("KumoTabular", Xtr, ytr, Xte)


def _tabpfn(version, Xtr, ytr, Xte):
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    m = TabPFNClassifier.create_default_for_version(getattr(ModelVersion, version), device=DEV)
    m.fit(Xtr.to_numpy(np.float32), ytr.to_numpy().astype(int))
    out = [m.predict_proba(Xte.iloc[b:b + 512].to_numpy(np.float32))[:, 1] for b in range(0, len(Xte), 512)]   # small batches: 8 GB GPU
    return np.concatenate(out)


def m_tabpfn_v2(Xtr, ytr, Xte, **k):
    return _tabpfn("V2", Xtr, ytr, Xte)


def m_tabpfn_v3(Xtr, ytr, Xte, **k):
    return _tabpfn("V3", Xtr, ytr, Xte)


def m_autogluon(Xtr, ytr, Xte, groups=None, **k):
    from autogluon.tabular import TabularPredictor
    d = Xtr.reset_index(drop=True).assign(y=ytr.to_numpy().astype(int))
    kw = {}
    if groups is not None:
        d["grp"] = pd.Series(groups).astype("category").cat.codes.to_numpy() % 8; kw["groups"] = "grp"
    path = OUT / f"ag_tmp_{os.getpid()}_{time.time_ns()}"
    p = TabularPredictor(label="y", eval_metric="roc_auc", path=str(path), verbosity=0, **kw).fit(
        d, presets="best_quality", time_limit=60 if A.smoke else k.get("time", A.ag_time), num_cpus="auto",
        num_gpus=1 if DEV == "cuda" else 0)
    pr = p.predict_proba(Xte.reset_index(drop=True))[1].to_numpy()
    import shutil; shutil.rmtree(path, ignore_errors=True)
    return pr


# MiniRocket works on the 28-day windows; it needs the full daily frames, so it takes them through k["frames"]
def rocket_features(F_tr, keep_tr, F_te, keep_te, n_fit=20000):
    from sktime.transformations.panel.rocket import MiniRocketMultivariate
    Xw_tr = GN.windows(F_tr, keep_tr).transpose(0, 2, 1); Xw_te = GN.windows(F_te, keep_te).transpose(0, 2, 1)
    idx = np.random.default_rng(7).choice(len(Xw_tr), min(n_fit, len(Xw_tr)), replace=False)
    mr = MiniRocketMultivariate(random_state=7, n_jobs=-1).fit(Xw_tr[idx])
    tr = mr.transform(Xw_tr).to_numpy(np.float32); te = mr.transform(Xw_te).to_numpy(np.float32)
    return tr, te


def m_minirocket(Xtr, ytr, Xte, frames=None, **k):
    tr, te = frames["rocket"]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000))
    return clf.fit(tr, ytr.to_numpy().astype(int)).predict_proba(te)[:, 1]


def m_hyb_icl_rocket(Xtr, ytr, Xte, frames=None, **k):
    tr, te = frames["rocket"]
    pca = make_pipeline(StandardScaler(), PCA(16, random_state=7)).fit(tr)
    a = pd.concat([Xtr.reset_index(drop=True), pd.DataFrame(pca.transform(tr), columns=[f"rk{i}" for i in range(16)])], axis=1)
    b = pd.concat([Xte.reset_index(drop=True), pd.DataFrame(pca.transform(te), columns=[f"rk{i}" for i in range(16)])], axis=1)
    return _sdm("TabICLv2", a, ytr, b)


MODELS = {"lightgbm": m_lightgbm, "ebm": m_ebm, "tabiclv2": m_tabiclv2, "kumo_tabular": m_kumo,
          "tabpfn_v2": m_tabpfn_v2, "tabpfn_v3": m_tabpfn_v3, "autogluon": m_autogluon,
          "minirocket": m_minirocket, "hyb_icl_rocket": m_hyb_icl_rocket}
if A.no_tabpfn or A.random_weights:
    MODELS.pop("tabpfn_v2"); MODELS.pop("tabpfn_v3")
elif not A.tabpfn_v3:                                     # v3 asks for an interactive login; off unless asked for
    MODELS.pop("tabpfn_v3")
if A.no_autogluon:
    MODELS.pop("autogluon")
CTX = {"tabiclv2": CTX_FM, "kumo_tabular": min(CTX_FM, 8000), "hyb_icl_rocket": CTX_FM, "tabpfn_v2": min(CTX_PFN, 5000), "tabpfn_v3": CTX_PFN}
NEEDS_ROCKET = {"minirocket", "hyb_icl_rocket"}


def run_models(name, setting, Ftr, Fte, keep_te, models):
    """fit each model on the labelled rows of Ftr, predict the kept rows of Fte; cache predictions per model"""
    f = OUT / f"P_{name}_{setting}.parquet"
    P = pd.read_parquet(f) if f.exists() else pd.DataFrame(index=range(int(keep_te.sum())))
    tr_lab = Ftr.y.notna().to_numpy() & (Ftr.day >= (29 if "synth" in setting else 0)).to_numpy()
    frames = {}
    for m in models:
        if m in P.columns:
            continue
        try:
            t1 = time.time()
            if m in NEEDS_ROCKET and "rocket" not in frames:
                tr_keep = tr_lab.copy()
                if tr_keep.sum() > 20000:                              # rocket features of at most 20,000 training windows (memory)
                    ix = np.where(tr_keep)[0]; drop = np.random.default_rng(7).choice(ix, len(ix) - 20000, replace=False); tr_keep[drop] = False
                frames["rocket"] = rocket_features(Ftr, tr_keep, Fte, keep_te); frames["tr_keep"] = tr_keep
            if m in NEEDS_ROCKET:
                D = Ftr[frames["tr_keep"]]
            else:
                D = cap_people(Ftr[tr_lab], CTX.get(m, 10 ** 9))
            Xtr, ytr = D[FEATS], D.y
            p = MODELS[m](Xtr, ytr, Fte[keep_te][FEATS], groups=D.person_id.to_numpy(), frames=frames)
            P[m] = p; P.to_parquet(f, index=False)
            STATUS.setdefault(m, "ok"); log(name, setting, m, f"auc {auc(Fte[keep_te].y, p):.3f}", f"{time.time()-t1:.0f}s")
        except Exception as e:
            STATUS[m] = f"{type(e).__name__}: {str(e)[:200]}"; log(name, setting, m, "FAILED", STATUS[m])
            if A.smoke:
                traceback.print_exc(limit=3)
    return P


def baselines(F, keep):
    E = F[keep]
    rule = E.bad_pct.fillna(E.hard_rate_past).fillna(0.2).to_numpy()
    persist = E.hard_today.fillna(E.hard_rate_past).fillna(0.2).to_numpy()
    # her past share of hard days on tomorrow's weekday (only past days; NaN-safe), else her overall share
    wk = np.full(len(F), np.nan)
    dow = np.round(np.arctan2(F.tom_dow_sin, F.tom_dow_cos) / (2 * np.pi) * 7) % 7
    for _, g in F.assign(dw=dow).groupby("person_id", sort=False):
        h = g.hard_today.to_numpy(); dd = g.dw.to_numpy(); acc = {}
        for i, t in enumerate(g.index):
            key = dd[i]
            if not np.isnan(key) and acc.get(key, [0, 0])[1] >= 3:
                wk[t] = acc[key][0] / acc[key][1]
            today = (dd[i] - 1) % 7 if not np.isnan(dd[i]) else np.nan        # today's weekday
            if not np.isnan(h[i]) and not np.isnan(today):
                s = acc.setdefault(today, [0, 0]); s[0] += h[i]; s[1] += 1
    weekday = pd.Series(wk[keep]).fillna(pd.Series(E.hard_rate_past.to_numpy())).fillna(0.2).to_numpy()
    return {"rule": rule, "persist": persist, "weekday": weekday}


def score(E, p, ref, nboot=1000):
    y = E.y.to_numpy(); pids = E.person_id.to_numpy(); people = np.unique(pids)
    rows = {q: np.where(pids == q)[0] for q in people}
    boots = [np.concatenate([rows[q] for q in RNG.choice(people, len(people))]) for _ in range(nboot)]
    a = [auc(y[b], p[b]) for b in boots]; d = [auc(y[b], p[b]) - auc(y[b], ref[b]) for b in boots]
    per = [auc(y[r], p[r]) for r in rows.values() if len(r) >= 10]
    return {"auroc": round(auc(y, p), 4), "ci95": [round(float(np.nanpercentile(a, 2.5)), 4), round(float(np.nanpercentile(a, 97.5)), 4)],
            "per_person_median": round(float(np.nanmedian(per)), 4) if np.isfinite(per).any() else None,
            "minus_rule": round(auc(y, p) - auc(y, ref), 4),
            "minus_rule_ci95": [round(float(np.nanpercentile(d, 2.5)), 4), round(float(np.nanpercentile(d, 97.5)), 4)]}


# ------------------------------------------------------------------ real data (6 datasets)
def real_part():
    names = NAMES[:2] if A.smoke else NAMES
    F = {n: pd.read_parquet(CA / f"F_{n}.parquet").sort_values(["person_id", "day"]).reset_index(drop=True) for n in names if (CA / f"F_{n}.parquet").exists()}
    if A.smoke:                                                          # small slice: 12 people per dataset
        F = {n: f[f.person_id.isin(f.person_id.unique()[:12])].reset_index(drop=True) for n, f in F.items()}
    S = pd.read_parquet(SYN / "transfer_features.parquet")
    S = S[S.person_id.isin(S.person_id.unique()[:60])] if A.smoke else S
    S = S.sort_values(["person_id", "day"]).reset_index(drop=True)
    all_models = list(MODELS)
    out = {"note": "REAL data, aggregates only; settings frozen, nothing tuned on real data; foundation models default settings",
           "device": DEV, "datasets": {}}
    for n, f in (list(F.items())[:1] if A.smoke else F.items()):     # smoke: predict only the first dataset
        keep = f.y.notna().to_numpy(); E = f[keep].reset_index(drop=True)
        log("==", n, "people", E.person_id.nunique(), "scored days", len(E))
        # S: trained on synthetic (transfer_features has only labelled training rows; MiniRocket needs full histories -> skipped for S)
        PS = run_models(n, "S_synth", S, f, keep, [m for m in all_models if m not in NEEDS_ROCKET])
        # R: leave this dataset out, train on the other real datasets
        O = pd.concat([F[o] for o in F if o != n], ignore_index=True).sort_values(["person_id", "day"]).reset_index(drop=True)
        PR = run_models(n, "R_lodo", O, f, keep, all_models)
        # W: same dataset, other people (5 folds by person); AutoGluon skipped here (time)
        fw = OUT / f"P_{n}_W_within.parquet"
        PW = pd.read_parquet(fw) if fw.exists() else pd.DataFrame(index=range(len(E)))
        todo = [m for m in all_models if m != "autogluon" and m not in PW.columns]
        if todo:
            parts = {m: np.full(len(E), np.nan) for m in todo}
            people = E.person_id.unique()
            for k, (_, te_p) in enumerate(GroupKFold(min(5, len(people))).split(people, groups=people)):
                te_ids = set(people[te_p])
                ftr = f[~f.person_id.isin(te_ids)].reset_index(drop=True); fte = f[f.person_id.isin(te_ids)].reset_index(drop=True)
                kte = fte.y.notna().to_numpy()
                tmp = run_models(f"{n}_fold{k}", "W_tmp", ftr, fte, kte, todo)
                pos = np.where(E.person_id.isin(te_ids).to_numpy())[0]
                for m in todo:
                    if m in tmp.columns:
                        parts[m][pos] = tmp[m].to_numpy()
                (OUT / f"P_{n}_fold{k}_W_tmp.parquet").unlink(missing_ok=True)
            for m, v in parts.items():
                if np.isfinite(v).any():
                    PW[m] = v
            PW.to_parquet(fw, index=False)
        B = baselines(f, keep)
        res = {"people": int(E.person_id.nunique()), "scored_days": int(len(E)), "hard_share": round(float(E.y.mean()), 3), "models": {}}
        for b, p in B.items():
            res["models"][b] = score(E, p, B["rule"], 200 if A.smoke else 1000)
        for tag, P in [("S", PS), ("R", PR), ("W", PW)]:
            for m in P.columns:
                res["models"][f"{tag}_{m}"] = score(E, P[m].to_numpy(), B["rule"], 200 if A.smoke else 1000)
            if tag == "R":                                       # fixed hybrid: mean rank of four models trained on other real data
                parts = [c for c in ["tabiclv2", "kumo_tabular", "lightgbm", "minirocket"] if c in P.columns]
                if len(parts) >= 2:
                    res["models"]["R_hyb_stack"] = score(E, np.mean([rank(P[c]) for c in parts], 0), B["rule"], 200 if A.smoke else 1000)
        out["datasets"][n] = res
        (RES / f"phase25_real{'_smoke' if A.smoke else ''}.json").write_text(json.dumps(out | {"status": STATUS}, indent=1))
        log(n, {k: v["auroc"] for k, v in res["models"].items()})


# ------------------------------------------------------------------ synthetic V0: Q1 (benchmark women) and Q2/Q4 (one row per woman)
def synth_part():
    TRAIN = [f"W{i:04d}" for i in range(1, 1401)]; VAL = [f"W{i:04d}" for i in range(1401, 1701)]; BENCH = [f"W{i:04d}" for i in range(1701, 2001)]
    if A.smoke:
        TRAIN, VAL, BENCH = TRAIN[:80], VAL[:30], BENCH[:30]
    P = pd.read_parquet(SYN / "persons.parquet"); D = pd.read_parquet(SYN / "daily.parquet")
    cache = SYN / ("transfer_features_all.parquet" if not A.smoke else "transfer_features_smoke.parquet")
    if cache.exists():
        F = pd.read_parquet(cache)
    else:
        ids = TRAIN + VAL + BENCH
        F = add_target(transfer_features(synth_common(P[P.person_id.isin(ids)], D[D.person_id.isin(ids)])))
        F.to_parquet(cache, index=False)
    F = F.sort_values(["person_id", "day"]).reset_index(drop=True)
    points = list(range(60, 180, 15))
    out = {"note": "SYNTHETIC v1.5; Q1 scored at the 8 forecast points against her own ratings tomorrow", "q1": {}}
    Ftr = F[F.person_id.isin(TRAIN)].reset_index(drop=True)
    Fte = F[F.person_id.isin(VAL + BENCH)].reset_index(drop=True)
    keep = (Fte.y.notna() & Fte.day.isin(points)).to_numpy()
    Pq = run_models("synth_valbench", "synth", Ftr, Fte, keep, list(MODELS))
    E = Fte[keep].reset_index(drop=True); B = baselines(Fte, keep)
    for split, ids in [("val", VAL), ("bench", BENCH)]:
        sel = E.person_id.isin(ids).to_numpy()
        out["q1"][split] = {b: round(auc(E.y[sel], p[sel]), 4) for b, p in B.items()} | \
                           {m: round(auc(E.y[sel], Pq[m].to_numpy()[sel]), 4) for m in Pq.columns}
        log("synth Q1", split, out["q1"][split])
    # Q2 (cycle pattern) and Q4 (PMDD): one row per naturally cycling woman, features as in phase 23
    from bw.model.features import woman_features
    import bw.cycle_pattern as CP
    PRt = pd.read_parquet(SYN / "pattern_results.parquet")
    W = woman_features(P, D, PRt).merge(P[["person_id", "cyclical_responder", "responder_window", "pmdd"]], on="person_id")
    W["pat_window_code"] = W.pat_window.map({CP.WINDOWS[1]: "period_1_3", CP.WINDOWS[0]: "week_before", CP.WINDOWS[2]: "days_4_8"})
    WC = ["n_cycles", "n_rated", "z_period_1_3", "z_days_4_8", "z_week_before", "z_rest", "wb_consistency", "period_consistency", "z_range",
          "adhd", "medicated", "asrs18_total", "wurs_total", "pat_available", "pat_found", "pat_p", "pat_diff"]
    Wn = W[W.natural == 1].copy()
    wtr, wva, wbe = Wn[Wn.person_id.isin(TRAIN)], Wn[Wn.person_id.isin(VAL)], Wn[Wn.person_id.isin(BENCH)]
    wm = [m for m in MODELS if m not in NEEDS_ROCKET]
    out["q4_pmdd_auroc"] = {}; out["q2_cycle_pattern"] = {}
    for m in wm:
        try:
            Xtr = wtr[WC].astype(float); f_ = lambda X, y, Xt: MODELS[m](X, y, Xt, groups=None, time=60, woman=True)
            pv = f_(Xtr, wtr.pmdd, wva[WC].astype(float)); pb = f_(Xtr, wtr.pmdd, wbe[WC].astype(float))
            out["q4_pmdd_auroc"][m] = {"val": round(auc(wva.pmdd, pv), 4), "bench": round(auc(wbe.pmdd, pb), 4)}
            # Q2: threshold = 97.5th percentile of out-of-fold scores of training women without pattern and without PMDD
            oof = np.zeros(len(wtr)); yr = wtr.cyclical_responder
            for a_, b_ in GroupKFold(5).split(Xtr, yr, wtr.person_id):
                oof[b_] = f_(Xtr.iloc[a_], yr.iloc[a_], Xtr.iloc[b_])
            non = ((wtr.cyclical_responder == 0) & (wtr.pmdd == 0)).to_numpy(); thr = float(np.quantile(oof[non], 0.975))
            res = {}
            for nm, d in [("val", wva), ("bench", wbe)]:
                fl = (f_(Xtr, yr, d[WC].astype(float)) > thr).astype(int)
                resp = (d.cyclical_responder == 1).to_numpy(); nonr = ((d.cyclical_responder == 0) & (d.pmdd == 0)).to_numpy()
                res[nm] = {"found_in_responders": round(float(fl[resp].mean()), 3), "false_finds": round(float(fl[nonr].mean()), 3)}
            out["q2_cycle_pattern"][m] = res
            log("synth Q2/Q4", m, out["q4_pmdd_auroc"][m], res.get("bench"))
        except Exception as e:
            STATUS[f"q2q4_{m}"] = f"{type(e).__name__}: {str(e)[:200]}"; log("synth Q2/Q4", m, "FAILED", STATUS[f"q2q4_{m}"])
    (RES / f"phase25_synth{'_smoke' if A.smoke else ''}.json").write_text(json.dumps(out | {"status": STATUS}, indent=1))


if A.only in ("all", "real"):
    real_part()
if A.only in ("all", "synth"):
    synth_part()
log("STATUS", json.dumps(STATUS, indent=1))
log("done")
