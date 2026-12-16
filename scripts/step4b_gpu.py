"""Step 4b, stage 5 (amendment 3 of docs/STEP4B_PLAN.md): GPU / foundation models and hybrids, then the final winner per question.
Ali's decision (9 Dec 2026): no "must run on the phone" limit; pick the model with the best score. All models and hybrids below
were fixed BEFORE this run; nothing is chosen on bench people or on the dataset being scored.

Synthetic v1.6 (Q1a t1, Q1b any3, Q2 illness): inputs = feature set full_v16; choice on validation people (AUROC on the 8 fixed
days), bench scored once. Same splits and metrics as scripts/step4b_synth_models.py (its functions are imported, not copied).
  tabpfn_v3|full_v16     TabPFN v3, context 10,000 training rows (whole people)
  tabiclv2|full_v16      TabICL v2, context 10,000 rows
  autogluon|full_v16     AutoGluon best_quality, 100,000 rows, folds grouped by person, 300 s
  gru|sequence           GRU 2 x 64 over the last 28 days of the daily signals (SEQ_SYN), 3 seeds, <= 150,000 training windows
  hyb_stack              mean rank of tabpfn_v3, tabiclv2, autogluon, lightgbm|full_v16
  hyb_gru_lgb            mean rank of gru and lightgbm|full_v16
  hyb_rule_lgb           LightGBM (the tuned lightgbm|full_v16 settings) that starts from the "like today" rule and learns a correction
  (lightgbm|full_v16 is refit with its step-4b settings; its validation AUROC must match step4b_synth_<mode>.json: reproducibility check)
Q4 PMDD hint (one row per natural-cycle woman, same profile and splits as scripts/step4b_cycle_pmdd.py):
  tabpfn_v3, tabiclv2, autogluon (120 s), hyb_stack (mean rank of tabpfn_v3, tabiclv2, lightgbm, logistic)
Real data, Q1a / Q1b, leave one dataset out (inputs = the transfer features, as scripts/step4b_real.py):
  R_tabpfn_v3 (context 10,000 rows), R_tabiclv2 (20,000), R_autogluon (all rows, 300 s)   trained on the 5 other datasets
  H_icl_rocket       transfer features + 16 principal components of MiniRocket features of the last 28 days -> TabICL v2
  H_stack            mean rank of R_tabpfn_v3, R_tabiclv2, R_autogluon, R_lightgbm
  H_real_synth       mean rank of R_logistic (real-trained) and S16f_lightgbm (synthetic-trained)
  H_rule_lgb         LightGBM that starts from the "like today" rule and learns a correction
  R_gru, H_gru_lgb   amendment 4 (10 Dec, added after the first results): GRU 2 x 64 over the last 28 days of the transfer signals
                     (SEQ_T), 3 seeds, trained on the 5 other datasets; and its mean rank with R_lightgbm
  Warning threshold for new models: 80th percentile of the model's own predictions on that dataset (about 6 warnings a month).
Report: real winner = best mean gain over "like today" across the 6 datasets; honest estimate = NESTED leave-one-dataset-out
(choose the model on 5 datasets, score it on the 6th, rotate). Synthetic winner = best validation AUROC among all step-4b models.

Usage (from brain_weather/, conda env bw2, GPU):
  python scripts/step4b_gpu.py synth fixed            (then: synth random)   options: --task t1|any3|illness|q4
  python scripts/step4b_gpu.py synth v1_7_fixed       (10 Dec: synthetic v1.7; then synth v1_7_random)
  python scripts/step4b_gpu.py real pmdata            (then lifesnaps ifh openmhc_hourly femstate relax)
  python scripts/step4b_gpu.py report
Options: --debug (every 10th person, *_debug files), --skip m1,m2, --ag-time S.
  --fake: stand-in models (code test without GPU models; *_debug files only; never reported).
Every finished model is cached (data/interim/step4b_gpu/), so a stopped run resumes where it stopped.
Output: reports/results/step4b_gpu_synth_<mode>.json, step4b_gpu_real_<dataset>.json, step4b_final.json
"""
import sys, json, time, argparse, pickle, warnings, importlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score
from bw.model import fm_models as FM
from bw.model.gru_numpy import SEQ_T
warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("what"); ap.add_argument("arg", nargs="?"); ap.add_argument("--task", default=None)
ap.add_argument("--debug", action="store_true"); ap.add_argument("--fake", action="store_true")
ap.add_argument("--skip", default=""); ap.add_argument("--ag-time", type=int, default=300)
A = ap.parse_args()
DBG = "_debug" if (A.debug or A.fake) else ""
SKIP = {s for s in A.skip.split(",") if s}
RES = ROOT / "reports" / "results"; CACHE = ROOT / "data" / "interim" / "step4b_gpu"; CACHE.mkdir(parents=True, exist_ok=True)
FM.configure(fake=A.fake, ag_time=A.ag_time, tmp=CACHE)
t0 = time.time(); log = lambda *x: print(f"[{time.time()-t0:6.0f}s]", *x, flush=True)
log("device", FM.CFG["device"], "FAKE STAND-IN MODELS (code test only)" if A.fake else "")
STATUS = {}
NAMES = ["pmdata", "lifesnaps", "ifh", "openmhc_hourly", "femstate", "relax"]
SEQ_SYN = ["bad_z", "hard_today", "checked_today", "mood_z", "calm_z", "energy_z", "focus_z", "task_start_z", "overwhelm_z",
           "restless_impulsive_z", "sensory_overload_z", "pain", "caffeine", "med_taken", "rhr_z", "hrv_sdnn_z", "sleep_min_z",
           "sleep_onset_h_z", "sleep_eff_z", "steps_z", "active_min_z", "wrist_temp_delta_z", "sleep_latency_min_z", "wakeups_z",
           "resp_rate_z", "walking_hr_z", "stand_time_z", "noise_dba_z", "reminder_log_z", "worn", "tom_period_1_3", "tom_days_4_8",
           "tom_week_before", "tom_dow_sin", "tom_dow_cos", "tom_weekend"]


def logit(p):
    p = np.clip(np.asarray(p, float), 0.02, 0.98); return np.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def run(cache_df, name, fn, n_rows):
    """fit/predict one model with caching; failures are logged and skipped (as in phase 25)"""
    if name in SKIP:
        return None
    if name in cache_df.columns:
        return cache_df[name].to_numpy()
    try:
        t1 = time.time(); p = np.asarray(fn(), float)
        assert len(p) == n_rows, f"{len(p)} predictions for {n_rows} rows"
        cache_df[name] = p; STATUS.setdefault(name, "ok"); log(name, f"done {time.time()-t1:.0f}s")
        return p
    except Exception as e:
        STATUS[name] = f"{type(e).__name__}: {str(e)[:300]}"; log(name, "FAILED", STATUS[name])
        return None


def import_with_argv(mod, argv):
    old = sys.argv; sys.argv = [old[0]] + argv
    try:
        return importlib.import_module(mod)
    finally:
        sys.argv = old


# ------------------------------------------------------------------ synthetic Q1a / Q1b / Q2
def synth_task(SM, F, task, ycol, cpu, OUT, mode):
    cols = SM.SETS["full_v16"]
    lab = F[ycol].notna().to_numpy()
    D = F[lab].copy(); D["y"] = D[ycol].astype(int)
    tr, va, be = (D[D.split == s] for s in ("train", "val", "bench"))
    nv, nb = len(va), len(be)
    cf = CACHE / f"P_synth_{mode}_{task}{DBG}.parquet"
    C = pd.read_parquet(cf) if cf.exists() else pd.DataFrame(index=range(nv + nb))
    Xte = pd.concat([va[cols], be[cols]]); ytr = tr.y
    save = lambda: C.to_parquet(cf, index=False)

    prm = cpu.get(task, {}).get("models", {}).get("lightgbm|full_v16", {}).get("params", ["15", "50"])
    lgb_args = (int(prm[0]), int(prm[1]))
    P = {}
    P["lightgbm|full_v16"] = run(C, "lightgbm|full_v16", lambda: SM.m_lgb(*lgb_args).fit(tr[cols].to_numpy(float), ytr.to_numpy())
                                 .predict_proba(Xte.to_numpy(float))[:, 1], nv + nb); save()
    for name, n_ctx, fn in [("tabpfn_v3|full_v16", 10000, FM.tabpfn_v3), ("tabiclv2|full_v16", 10000, FM.tabiclv2)]:
        Dc = FM.cap_people(tr, n_ctx); P[name] = run(C, name, lambda: fn(Dc[cols], Dc.y, Xte), nv + nb); save()
    Da = FM.cap_people(tr, 100000)
    P["autogluon|full_v16"] = run(C, "autogluon|full_v16", lambda: FM.autogluon(Da[cols], Da.y, Xte, groups=Da.person_id.to_numpy()), nv + nb); save()

    def gru_fn():
        trw = FM.cap_people(tr[tr.day >= 29], 150000)
        k_tr = F.index.isin(trw.index); k_va = F.index.isin(va.index); k_be = F.index.isin(be.index)
        Wtr = FM.windows(F, SEQ_SYN, k_tr); Wva = FM.windows(F, SEQ_SYN, k_va); Wbe = FM.windows(F, SEQ_SYN, k_be)
        ytr_w = D.loc[F.index[k_tr], "y"].to_numpy()          # F order == D order for kept rows
        (pv, pb), info = FM.gru(Wtr, ytr_w, F.person_id.to_numpy()[k_tr], [Wva, Wbe]); OUT.setdefault("_gru_info", {})[task] = info
        return np.concatenate([pv, pb])
    P["gru|sequence"] = run(C, "gru|sequence", gru_fn, nv + nb); save()

    def rule_lgb():
        r_tr, r_te = SM.rule(tr, task), np.concatenate([SM.rule(va, task), SM.rule(be, task)])
        m = SM.m_lgb(*lgb_args).fit(tr[cols].to_numpy(float), ytr.to_numpy(), init_score=logit(r_tr))
        return sigmoid(m.predict_proba(Xte.to_numpy(float), raw_score=True) + logit(r_te))
    P["hyb_rule_lgb"] = run(C, "hyb_rule_lgb", rule_lgb, nv + nb); save()

    def hyb(names):
        parts = [P[n] for n in names if P.get(n) is not None]
        if len(parts) < 2:
            return None
        return np.concatenate([FM.mean_rank(*[p[:nv] for p in parts]), FM.mean_rank(*[p[nv:] for p in parts])])
    P["hyb_stack"] = hyb(["tabpfn_v3|full_v16", "tabiclv2|full_v16", "autogluon|full_v16", "lightgbm|full_v16"])
    P["hyb_gru_lgb"] = hyb(["gru|sequence", "lightgbm|full_v16"])

    res = {"rows": {"train": len(tr), "val": nv, "bench": nb}, "models": {}, "status": {}}
    for k, p in P.items():
        if p is None:
            res["status"][k] = STATUS.get(k, "not run"); continue
        pv, pb = p[:nv], p[nv:]; thr = np.percentile(pv, 80)
        res["models"][k] = {"val": SM.metrics(va, pv, thr), "bench": SM.metrics(be, pb, thr), "rank_scores": k.startswith("hyb_") and k != "hyb_rule_lgb"}
        res["status"][k] = "ok"
        log(task, k, "val", round(res["models"][k]["val"]["auroc_points"], 4), "bench", round(res["models"][k]["bench"]["auroc_points"], 4))
    old = cpu.get(task, {}).get("models", {}).get("lightgbm|full_v16")
    if old and "lightgbm|full_v16" in res["models"]:
        res["repro_lightgbm_val_diff"] = abs(res["models"]["lightgbm|full_v16"]["val"]["auroc_points"] - old["val"]["auroc_points"])
        log(task, "reproducibility: lightgbm|full_v16 validation AUROC difference vs step 4b", round(res["repro_lightgbm_val_diff"], 6))
    # overall winner among ALL step-4b models (CPU file + this file), on validation
    cand = {k: v["val"]["auroc_points"] for k, v in cpu.get(task, {}).get("models", {}).items() if "|" in k}
    cand.update({k: v["val"]["auroc_points"] for k, v in res["models"].items()})
    win = max(cand, key=cand.get); res["overall_winner"] = win; res["overall_winner_from"] = "gpu" if win in res["models"] and win not in cpu.get(task, {}).get("models", {}) else "cpu"
    if res["overall_winner_from"] == "gpu":
        pb = P[win][nv:]
        res["overall_winner_bench_gain_vs_rule_ci95"] = SM.boot_gain(be, pb, SM.rule(be, task), n=50 if DBG else 1000)
        bb = be.assign(p=pb)
        res["overall_winner_bench_by_group"] = {f"{c}={v}": {"auroc_all": SM.auc(g.y, g.p), "people": int(g.person_id.nunique())}
                                                for c in ("sex", "cycle_status") for v, g in bb.groupby(c)}
    log(task, "overall winner (validation)", win, round(cand[win], 4))
    return res


def synth_q4(mode, cpu4, OUT):
    CPM = importlib.import_module("step4b_cycle_pmdd")
    from bw.model.features import woman_features
    from bw import cycle_pattern as CP
    SRC = ROOT / "data" / "synthetic" / (mode if str(mode).startswith("v1_") else f"v1_6_{mode}")
    P = pd.read_parquet(SRC / "persons.parquet"); D = pd.read_parquet(SRC / "daily.parquet")
    P = P[P.sex == "female"]; D = D[D.person_id.isin(P.person_id)]
    PR = pd.read_parquet(SRC / "pattern_results_4b.parquet")         # made by step4b_cycle_pmdd.py synth <mode>
    W = woman_features(P, D, PR).merge(P[["person_id", "cyclical_responder", "responder_window", "pmdd"]], on="person_id")
    W = W[W.natural == 1]; n = W.person_id.str[1:].astype(int)
    if DBG:
        W = W[n % 10 == 0]; n = W.person_id.str[1:].astype(int)
    tr, va, be = W[n <= 1400], W[(n > 1400) & (n <= 1700)], W[n > 1700]; grp = lambda d: d.person_id.str[1:].astype(int)
    Xc = CPM.WCOLS; Xte = pd.concat([va[Xc], be[Xc]]); nv, nb = len(va), len(be)
    cf = CACHE / f"P_synth_{mode}_q4{DBG}.parquet"
    C = pd.read_parquet(cf) if cf.exists() else pd.DataFrame(index=range(nv + nb)); save = lambda: C.to_parquet(cf, index=False)
    Pq = {}
    Pq["lightgbm"] = run(C, "lightgbm", lambda: lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=20,
                                                                    random_state=7, verbose=-1).fit(tr[Xc], tr.pmdd).predict_proba(Xte)[:, 1], nv + nb)
    Pq["logistic"] = run(C, "logistic", lambda: CPM.m_log(CPM.tune_C(tr[Xc], tr.pmdd, grp(tr))).fit(tr[Xc], tr.pmdd).predict_proba(Xte)[:, 1], nv + nb)
    Pq["tabpfn_v3"] = run(C, "tabpfn_v3", lambda: FM.tabpfn_v3(tr[Xc], tr.pmdd, Xte), nv + nb); save()
    Pq["tabiclv2"] = run(C, "tabiclv2", lambda: FM.tabiclv2(tr[Xc], tr.pmdd, Xte), nv + nb); save()
    Pq["autogluon"] = run(C, "autogluon", lambda: FM.autogluon(tr[Xc], tr.pmdd, Xte, time_limit=120), nv + nb); save()
    parts = [Pq[k] for k in ("tabpfn_v3", "tabiclv2", "lightgbm", "logistic") if Pq.get(k) is not None]
    Pq["hyb_stack"] = np.concatenate([FM.mean_rank(*[p[:nv] for p in parts]), FM.mean_rank(*[p[nv:] for p in parts])]) if len(parts) >= 2 else None
    res = {"women": {"train": len(tr), "val": nv, "bench": nb}, "models": {}}
    for k, p in Pq.items():
        if p is None:
            continue
        res["models"][k] = {"val_auroc": SM_auc(va.pmdd, p[:nv]), "bench_auroc": SM_auc(be.pmdd, p[nv:]),
                            "bench_pr_auc": float(average_precision_score(be.pmdd, p[nv:])), "bench_base_rate": float(be.pmdd.mean())}
        log("q4", k, {a: round(b, 3) for a, b in res["models"][k].items()})
    if "lightgbm" in res["models"] and "lightgbm" in cpu4:
        res["repro_lightgbm_val_diff"] = abs(res["models"]["lightgbm"]["val_auroc"] - cpu4["lightgbm"]["val_auroc"])
        log("q4 reproducibility: lightgbm validation AUROC difference vs step 4b", round(res["repro_lightgbm_val_diff"], 6))
    cand = {k: v["val_auroc"] for k, v in cpu4.items() if isinstance(v, dict)}; cand.update({k: v["val_auroc"] for k, v in res["models"].items()})
    res["overall_winner"] = max(cand, key=cand.get); log("q4 overall winner (validation)", res["overall_winner"], round(cand[res["overall_winner"]], 4))
    return res


def SM_auc(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float); ok = ~np.isnan(y) & ~np.isnan(p)
    return float(roc_auc_score(y[ok], p[ok])) if ok.sum() > 10 and len(set(y[ok])) == 2 else float("nan")


def stage_synth(mode):
    SM = import_with_argv("step4b_synth_models", [mode])
    out_f = RES / f"step4b_gpu_synth_{mode}{DBG}.json"; OUT = json.loads(out_f.read_text()) if out_f.exists() else {}
    cpu_f = RES / f"step4b_synth_{mode}{'_debug' if A.debug and (RES / f'step4b_synth_{mode}_debug.json').exists() else ''}.json"
    cpu = json.loads(cpu_f.read_text()); log("compared with", cpu_f.name)
    has_q4 = (ROOT / "data" / "synthetic" / (mode if str(mode).startswith("v1_") else f"v1_6_{mode}") / "pattern_results_4b.parquet").exists()   # Q4 needs step4b_cycle_pmdd.py synth <mode>
    tasks = [A.task] if A.task else ["t1", "any3", "illness"] + (["q4"] if has_q4 else [])
    F = None
    for task in tasks:
        if task == "q4":
            cpm = RES / f"step4b_cycle_pmdd_{mode}.json"
            cpu4 = {k: v for k, v in json.loads(cpm.read_text())["q4"].items() if k != "winner"} if cpm.exists() else {}
            OUT["q4"] = synth_q4(mode, cpu4, OUT)
        else:
            if F is None:
                F = pd.read_parquet(ROOT / "data" / "synthetic" / (mode if str(mode).startswith("v1_") else f"v1_6_{mode}") / "features_4b.parquet")
                Pp = pd.read_parquet(ROOT / "data" / "synthetic" / (mode if str(mode).startswith("v1_") else f"v1_6_{mode}") / "persons.parquet")[["person_id", "sex", "cycle_status"]]
                F = F.merge(Pp, on="person_id", how="left").reset_index(drop=True)      # keep the file's row order (= step 4b's order)
                assert (F.person_id != F.person_id.shift()).sum() == F.person_id.nunique(), "people not contiguous"
                assert (F.groupby("person_id").day.diff().dropna() > 0).all(), "days not ascending"
                F["split"] = F.person_id.map(SM.split)
                if DBG:
                    F = F[F.person_id.str[1:].astype(int) % 10 == 0].reset_index(drop=True)
            ycol = SM.TASKS[task][0]
            OUT[task] = synth_task(SM, F, task, ycol, cpu, OUT, mode)
        OUT["_status"] = STATUS; OUT["_fake_models"] = A.fake; OUT["_checks"] = FM.CFG.get("checks", [])
        out_f.write_text(json.dumps(OUT, indent=1, default=float))
    log("done", out_f.name)


# ------------------------------------------------------------------ real data, leave one dataset out
def stage_real(name):
    SR = importlib.import_module("step4b_real")
    E0 = SR.load(name)
    O0 = pd.concat([SR.load(o).assign(person_id=lambda d, o=o: o + ":" + d.person_id.astype(str)) for o in NAMES if o != name], ignore_index=True)
    FEATS = SR.FEATS; out = {}
    cpu_f = RES / f"step4b_real_{name}.json"; cpu = json.loads(cpu_f.read_text()) if cpu_f.exists() else {}
    for task in ("t1", "any3"):
        yc = f"y_{task}"; keep_te = E0[yc].notna().to_numpy()
        E = E0[keep_te].reset_index(drop=True).assign(y=lambda d: d[yc].astype(int)); n = len(E)
        O = O0[O0[yc].notna()]; X, y = O[FEATS], O[yc].astype(int)
        rule = E.bad_pct.fillna(E.hard_rate_past).fillna(0.2).to_numpy()
        rule_O = O.bad_pct.fillna(O.hard_rate_past).fillna(0.2).to_numpy()
        cf = CACHE / f"P_real_{name}_{task}{DBG}.parquet"
        C = pd.read_parquet(cf) if cf.exists() else pd.DataFrame(index=range(n)); save = lambda: C.to_parquet(cf, index=False)
        P = {}
        P["R_logistic"] = run(C, "R_logistic", lambda: SR.m_log().fit(X, y).predict_proba(E[FEATS])[:, 1], n)
        P["R_lightgbm"] = run(C, "R_lightgbm", lambda: SR.m_lgb(X, y).predict(E[FEATS]), n)
        sp = SR.MOD / f"real_S16f_{task}.pkl"
        P["S16f_lightgbm"] = run(C, "S16f_lightgbm", lambda: lgb.Booster(model_str=pickle.load(open(sp, "rb"))["lightgbm"]).predict(E[FEATS]), n); save()
        Dp = FM.cap_people(O, 10000); P["R_tabpfn_v3"] = run(C, "R_tabpfn_v3", lambda: FM.tabpfn_v3(Dp[FEATS], Dp[yc], E[FEATS]), n); save()
        Di = FM.cap_people(O, 20000); P["R_tabiclv2"] = run(C, "R_tabiclv2", lambda: FM.tabiclv2(Di[FEATS], Di[yc], E[FEATS]), n); save()
        P["R_autogluon"] = run(C, "R_autogluon", lambda: FM.autogluon(X, y, E[FEATS], groups=O.person_id.to_numpy()), n); save()

        def icl_rocket():
            keep_tr = O0[yc].notna().to_numpy().copy()
            if keep_tr.sum() > 20000:
                ix = np.where(keep_tr)[0]; keep_tr[np.random.default_rng(7).choice(ix, len(ix) - 20000, replace=False)] = False
            R_tr, R_te = FM.rocket_features(FM.windows(O0, SEQ_T, keep_tr), FM.windows(E0, SEQ_T, keep_te))
            return FM.icl_rocket(O0[keep_tr][FEATS], O0[keep_tr][yc].astype(int), E[FEATS], R_tr, R_te)
        P["H_icl_rocket"] = run(C, "H_icl_rocket", icl_rocket, n); save()

        def rule_lgb():
            prm = dict(objective="binary", verbosity=-1, learning_rate=0.03, num_leaves=15, min_child_samples=100, feature_fraction=0.8,
                       bagging_fraction=0.8, bagging_freq=1, seed=7)                       # the R_lightgbm settings of step4b_real.py
            b = lgb.train(prm, lgb.Dataset(X, y, init_score=logit(rule_O)), 400)
            return sigmoid(b.predict(E[FEATS], raw_score=True) + logit(rule))
        P["H_rule_lgb"] = run(C, "H_rule_lgb", rule_lgb, n); save()
        hy = lambda names: FM.mean_rank(*[P[k] for k in names if P.get(k) is not None]) if sum(P.get(k) is not None for k in names) >= 2 else None
        P["H_stack"] = hy(["R_tabpfn_v3", "R_tabiclv2", "R_autogluon", "R_lightgbm"])
        P["H_real_synth"] = hy(["R_logistic", "S16f_lightgbm"])
        sp17 = SR.MOD / f"real_S17f_{task}.pkl"                                    # 10 Dec: the same hybrid with v1.7 (B7)
        if sp17.exists():
            P["S17f_lightgbm"] = run(C, "S17f_lightgbm", lambda: lgb.Booster(model_str=pickle.load(open(sp17, "rb"))["lightgbm"]).predict(E[FEATS]), n); save()
            P["H_real_synth17"] = hy(["R_logistic", "S17f_lightgbm"])

        def gru_fn():                                   # amendment 4 (10 Dec): the GRU on the real data, leave one dataset out
            keep_tr = O0[yc].notna().to_numpy()
            (p,), info = FM.gru(FM.windows(O0, SEQ_T, keep_tr), O0[yc].to_numpy()[keep_tr].astype(int), O0.person_id.to_numpy()[keep_tr],
                                [FM.windows(E0, SEQ_T, keep_te)])
            out.setdefault("_gru_info", {})[task] = info
            return p
        P["R_gru"] = run(C, "R_gru", gru_fn, n); save()
        P["H_gru_lgb"] = hy(["R_gru", "R_lightgbm"])
        out[task] = {"people": int(E.person_id.nunique()), "rows": n, "models": {}, "status": {}}
        for k, p in P.items():
            if p is None:
                out[task]["status"][k] = STATUS.get(k, "not run"); continue
            out[task]["models"][k] = SR.score(E, p, np.percentile(p, 80), rule, nboot=50 if DBG else 500, seed=1); out[task]["status"][k] = "ok"
        for k in ("R_logistic", "R_lightgbm", "S16f_lightgbm"):
            if cpu and k in out[task]["models"] and k in cpu.get(task, {}).get("models", {}):
                out[task].setdefault("repro_auroc_diff", {})[k] = abs(out[task]["models"][k]["auroc"] - cpu[task]["models"][k]["auroc"])
        log(name, task, {k: round(v["auroc"], 3) for k, v in out[task]["models"].items()}, "repro", out[task].get("repro_auroc_diff"))
    out["_status"] = STATUS; out["_fake_models"] = A.fake; out["_checks"] = FM.CFG.get("checks", [])
    (RES / f"step4b_gpu_real_{name}{DBG}.json").write_text(json.dumps(out, indent=1, default=float))
    log("done")


# ------------------------------------------------------------------ final report
def report():
    final = {"note": "Step 4b final comparison (CPU models of 9 Dec + GPU models and hybrids of amendment 3). "
                     "Real winner = best mean gain over 'like today' across the 6 datasets; honest estimate = nested leave-one-dataset-out.",
             "real": {}, "synthetic": {}}
    R = {}
    for n in NAMES:
        a, b = RES / f"step4b_real_{n}.json", RES / f"step4b_gpu_real_{n}{DBG}.json"
        if a.exists() and b.exists():
            ca, cb = json.loads(a.read_text()), json.loads(b.read_text())
            R[n] = {t: {**cb[t]["models"], **ca[t]["models"]} for t in ("t1", "any3")}     # CPU numbers kept where both exist
    final["real"]["datasets"] = list(R)
    for task in ("t1", "any3"):
        if len(R) < 2:
            break
        models = sorted(set.intersection(*[set(R[n][task]) for n in R]) - {"rule", "weekday"})
        gain = {m: {n: R[n][task][m]["gain_vs_rule"] for n in R} for m in models}
        mean_gain = {m: float(np.mean(list(g.values()))) for m, g in gain.items()}
        sig = {m: sum(R[n][task][m]["gain_ci95"][0] > 0 for n in R) for m in models}
        nested = []
        for k in R:
            pick = max(models, key=lambda m: np.mean([gain[m][j] for j in R if j != k]))
            nested.append({"held_out": k, "picked_on_other_5": pick, "gain_on_held_out": gain[pick][k],
                           "ci95_on_held_out": R[k][task][pick]["gain_ci95"]})
        win = max(models, key=mean_gain.get)
        final["real"][task] = {"winner": win, "winner_mean_gain": mean_gain[win], "winner_datasets_ci_above_0": sig[win],
                               "nested_mean_gain": float(np.mean([x["gain_on_held_out"] for x in nested])), "nested": nested,
                               "mean_gain": dict(sorted(mean_gain.items(), key=lambda kv: -kv[1])), "datasets_ci_above_0": sig,
                               "auroc": {m: {n: R[n][task][m]["auroc"] for n in R} for m in models + ["rule"]},
                               "per_person_auroc": {m: {n: R[n][task][m]["per_person_auroc"] for n in R} for m in models + ["rule"]}}
    for mode in ("fixed", "random", "v1_7_fixed", "v1_7_random"):
        a, b = RES / f"step4b_synth_{mode}.json", RES / f"step4b_gpu_synth_{mode}{DBG}.json"
        if not (a.exists() and b.exists()):
            continue
        ca, cb = json.loads(a.read_text()), json.loads(b.read_text()); final["synthetic"][mode] = {}
        for task in ("t1", "any3", "illness"):
            if task not in cb:
                continue
            allm = {**cb[task]["models"], **ca[task]["models"]}
            win = cb[task]["overall_winner"]
            final["synthetic"][mode][task] = {"winner": win, "winner_val": allm[win]["val"]["auroc_points"], "winner_bench": allm[win]["bench"]["auroc_points"],
                                              "winner_bench_per_person": allm[win]["bench"]["per_person_auroc"],
                                              "winner_bench_gain_ci95": cb[task].get("overall_winner_bench_gain_vs_rule_ci95") or ca[task]["winner_bench_gain_vs_rule_ci95"],
                                              "table": {k: {"val": round(v["val"]["auroc_points"], 4), "bench": round(v["bench"]["auroc_points"], 4),
                                                            "bench_pp": round(v["bench"]["per_person_auroc"], 4)} for k, v in allm.items()}}
        if "q4" in cb:
            final["synthetic"][mode]["q4"] = {"winner": cb["q4"]["overall_winner"], "gpu_models": cb["q4"]["models"]}
    final["synthetic_versions"] = {"fixed": "v1.6 (history: run before v1.7 was generated)", "random": "v1.6 (history)",
                                   "v1_7_fixed": "v1.7, main: app winners come from here", "v1_7_random": "v1.7 randomised: robustness check"}
    (RES / f"step4b_final{DBG}.json").write_text(json.dumps(final, indent=1, default=float))
    for t in ("t1", "any3"):
        if t in final["real"]:
            r = final["real"][t]
            print(f"REAL {t}: winner {r['winner']} mean gain {r['winner_mean_gain']:+.4f} (CI>0 on {r['winner_datasets_ci_above_0']}/6), "
                  f"nested honest estimate {r['nested_mean_gain']:+.4f}; picks {[x['picked_on_other_5'] for x in r['nested']]}")
            print("   top 8:", {k: round(v, 4) for k, v in list(r["mean_gain"].items())[:8]})
    for mode, d in final["synthetic"].items():
        for t, v in d.items():
            print(f"SYNTH {mode} ({final['synthetic_versions'].get(mode, '')}) {t}: winner {v['winner']}", {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items() if k not in ("table", "gpu_models", "winner")})


if __name__ == "__main__":
    if A.what == "synth":
        stage_synth(A.arg)
    elif A.what == "real":
        stage_real(A.arg)
    else:
        report()
