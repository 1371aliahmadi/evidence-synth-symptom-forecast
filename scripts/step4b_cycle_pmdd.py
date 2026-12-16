"""Step 4b, stage 3: Q3 personal cycle pattern and Q4 PMDD hint (women with a natural cycle). Rules: docs/STEP4B_PLAN.md.
Synthetic v1.6 (women W0001-1400 train, W1401-1700 validation, W1701-2000 bench), same method as v1.5 (phase23_models.py):
  Q3: the app's statistical test (bw/cycle_pattern.py personal_pattern, 300 shifts) and a logistic model on her cycle profile
      (threshold: false finds <= 2.5% on training women). Scored: found in women with a built-in pattern, false finds in women
      with neither a pattern nor PMDD, right window when found.
  Q4: logistic, LightGBM and the week-before rule on her cycle profile; AUROC (+ PR-AUC) for the PMDD flag.
Real data (checks, no labels for accuracy):
  fem-state, leave one cycle out: her hardest window in the other cycles; is it above her average in the left-out cycle?
      Compared with a random window (chance), for women where the test finds a pattern vs not.
  C-PASS (20 people, DRSP): does our week-before rule agree with the C-PASS-style 30% premenstrual increase?
Usage: python scripts/step4b_cycle_pmdd.py synth fixed|random|v1_7_fixed|v1_7_random  |  python scripts/step4b_cycle_pmdd.py real
Output: reports/results/step4b_cycle_pmdd_<mode>.json, step4b_cycle_pmdd_real.json
"""
import sys, json, time, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
from bw.model.features import woman_features, ITEMS, _cycle_from_log
from bw import cycle_pattern as CP
warnings.filterwarnings("ignore")
RES = ROOT / "reports" / "results"; t0 = time.time(); log = lambda *x: print(f"[{time.time()-t0:6.0f}s]", *x, flush=True)
WCOLS = ["n_cycles", "n_rated", "z_period_1_3", "z_days_4_8", "z_week_before", "z_rest", "wb_consistency", "period_consistency", "z_range",
         "adhd", "medicated", "asrs18_total", "wurs_total", "pat_available", "pat_found", "pat_p", "pat_diff"]


def auc(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float); ok = ~np.isnan(y) & ~np.isnan(p)
    return float(roc_auc_score(y[ok], p[ok])) if ok.sum() > 10 and len(set(y[ok])) == 2 else np.nan


def m_log(C): return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), LogisticRegression(C=C, max_iter=3000))


def tune_C(X, y, g):
    return max((0.01, 0.1, 1.0), key=lambda C: np.mean([auc(y.iloc[te], m_log(C).fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[te])[:, 1])
                                                        for tr, te in GroupKFold(5).split(X, y, g)]))


def synth(mode):
    SRC = ROOT / "data" / "synthetic" / (mode if mode.startswith("v1_") else f"v1_6_{mode}")
    P = pd.read_parquet(SRC / "persons.parquet"); D = pd.read_parquet(SRC / "daily.parquet")
    P = P[P.sex == "female"]; D = D[D.person_id.isin(P.person_id)]
    cache = SRC / "pattern_results_4b.parquet"
    if cache.exists():
        PR = pd.read_parquet(cache)
    else:
        rows = []
        for pid, g in D.groupby("person_id", sort=False):
            g = g.sort_values("day").reset_index(drop=True); _, _, _, starts = _cycle_from_log(g.bleeding)
            r = {"person_id": pid, "pat_available": 0, "pat_found": 0, "pat_p": np.nan, "pat_diff": np.nan, "pat_window": None}
            if len(starts) >= 3:
                res = CP.personal_pattern(-g[ITEMS].mean(axis=1), CP.cycle_frame(pd.Series(pd.to_datetime(g.date)), [g.date.iloc[s] for s in starts]), n_perm=300)
                if res.get("available"):
                    r.update(pat_available=1, pat_found=int(res["pattern_found"]), pat_p=res["p"], pat_diff=res["difference_sd"],
                             pat_window=res.get("hardest_window") or max(res["by_window_sd"], key=res["by_window_sd"].get))
            rows.append(r)
        PR = pd.DataFrame(rows); PR.to_parquet(cache, index=False); log("pattern tests", len(PR))
    W = woman_features(P, D, PR).merge(P[["person_id", "cyclical_responder", "responder_window", "pmdd"]], on="person_id")
    W["pat_window_code"] = W.pat_window.map({CP.WINDOWS[1]: "period_1_3", CP.WINDOWS[0]: "week_before", CP.WINDOWS[2]: "days_4_8"})
    W = W[W.natural == 1]; n = W.person_id.str[1:].astype(int)
    tr, va, be = W[n <= 1400], W[(n > 1400) & (n <= 1700)], W[n > 1700]; grp = lambda d: d.person_id.str[1:].astype(int)

    def q3_score(d, flag, window):
        resp = d.cyclical_responder == 1; non = (d.cyclical_responder == 0) & (d.pmdd == 0); hit = resp & (flag == 1)
        return {"found_in_pattern_women": float(flag[resp].mean()), "false_finds": float(flag[non].mean()),
                "right_window_when_found": float((window[hit] == d.responder_window[hit]).mean()) if hit.sum() else None,
                "n_pattern_women": int(resp.sum()), "n_no_pattern_no_pmdd": int(non.sum())}
    out = {"q3": {}, "q4": {}}
    for nm, d in [("val", va), ("bench", be)]:
        out["q3"].setdefault("engine_test", {})[nm] = q3_score(d, d.pat_found.fillna(0).astype(int), d.pat_window_code)
    X, y = tr[WCOLS], tr.cyclical_responder; C = tune_C(X, y, grp(tr)); m = m_log(C).fit(X, y)
    oof = np.zeros(len(tr))
    for a_, b_ in GroupKFold(5).split(X, y, grp(tr)):
        oof[b_] = m_log(C).fit(X.iloc[a_], y.iloc[a_]).predict_proba(X.iloc[b_])[:, 1]
    thr = float(np.quantile(oof[((tr.cyclical_responder == 0) & (tr.pmdd == 0)).to_numpy()], 0.975))
    for nm, d in [("val", va), ("bench", be)]:
        flag = pd.Series((m.predict_proba(d[WCOLS])[:, 1] > thr).astype(int), index=d.index)
        win = d[["z_period_1_3", "z_days_4_8", "z_week_before"]].fillna(-np.inf).idxmax(axis=1).str[2:]
        out["q3"].setdefault("model_logistic", {})[nm] = q3_score(d, flag, win.where(d.pat_window_code.isna(), d.pat_window_code))
    out["q3"]["model_logistic"]["threshold"] = thr; out["q3"]["model_logistic"]["C"] = C
    out["q3"]["winner"] = "engine_test" if out["q3"]["engine_test"]["val"]["false_finds"] <= 0.025 and \
        out["q3"]["engine_test"]["val"]["found_in_pattern_women"] >= out["q3"]["model_logistic"]["val"]["found_in_pattern_women"] else "model_logistic"
    yp = tr.pmdd
    preds = {}
    C4 = tune_C(tr[WCOLS], yp, grp(tr)); m4 = m_log(C4).fit(tr[WCOLS], yp); preds["logistic"] = (m4.predict_proba(va[WCOLS])[:, 1], m4.predict_proba(be[WCOLS])[:, 1])
    b = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=20, random_state=7, verbose=-1).fit(tr[WCOLS], yp)
    preds["lightgbm"] = (b.predict_proba(va[WCOLS])[:, 1], b.predict_proba(be[WCOLS])[:, 1])
    rule = lambda d: (d.z_week_before.fillna(0) * d.wb_consistency.fillna(0.5)).to_numpy()
    preds["rule_week_before"] = (rule(va), rule(be))
    for k, (pv, pb) in preds.items():
        out["q4"][k] = {"val_auroc": auc(va.pmdd, pv), "bench_auroc": auc(be.pmdd, pb), "bench_pr_auc": float(average_precision_score(be.pmdd, pb)),
                        "bench_base_rate": float(be.pmdd.mean())}
    out["q4"]["winner"] = max(preds, key=lambda k: out["q4"][k]["val_auroc"])
    out["women"] = {"train": len(tr), "val": len(va), "bench": len(be)}
    (RES / f"step4b_cycle_pmdd_{mode}.json").write_text(json.dumps(out, indent=1, default=float))
    log(json.dumps({"q3_bench": {k: out["q3"][k]["bench"] for k in ("engine_test", "model_logistic")}, "q4": out["q4"]}, default=float))


def real():
    import step1c_correlation_map as S1
    out = {}
    d, _ = S1.femstate()
    rng = np.random.default_rng(20261209); rows = []
    for pid, g in d.groupby("person_id", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        g = g[g.cyc >= 0]
        if g.cyc.nunique() < 3 or g["mood"].notna().sum() < 30:
            continue
        z = (g["mood"] - g["mood"].mean()) / (g["mood"].std() or np.nan)
        last = g.groupby("cyc").dsl.transform("max"); to_next = last - g.dsl + 1
        win = np.select([g.dsl <= 3, (g.dsl >= 4) & (g.dsl <= 8), to_next <= 7], ["period_1_3", "days_4_8", "week_before"], "rest")
        g = g.assign(z=z, win=win)
        for c in g.cyc.unique():
            other, here = g[g.cyc != c], g[g.cyc == c]
            prof = other.groupby("win").z.mean().drop("rest", errors="ignore").dropna()
            hm = here.groupby("win").z.mean()
            if len(prof) < 2 or here.z.notna().sum() < 10:
                continue
            pick = prof.idxmax(); rnd = rng.choice(list(prof.index))
            if pick in hm and rnd in hm:
                rows.append({"person_id": pid, "cycle": c, "hit": float(hm[pick] > here.z.mean()), "chance": float(hm[rnd] > here.z.mean()),
                             "profile_range": float(prof.max() - prof.min())})
    R = pd.DataFrame(rows)
    strong = R.groupby("person_id").profile_range.transform("first") >= R.profile_range.median()
    out["femstate_leave_one_cycle_out"] = {"women": int(R.person_id.nunique()), "cycles": len(R),
                                           "hardest_window_repeats": float(R.hit.mean()), "random_window_repeats": float(R.chance.mean()),
                                           "women_with_strong_profile": {"repeats": float(R[strong].hit.mean()), "random": float(R[strong].chance.mean())}}
    C = pd.read_csv(ROOT.parent / "datasets" / "cpass_PMDD" / "PMDD_data.csv")
    pre = C[C.phase == "pre"].groupby(["subject", "cycle"]).drsp_score.mean(); post = C[C.phase == "post"].groupby(["subject", "cycle"]).drsp_score.mean()
    sd = C.groupby("subject").drsp_score.std()
    x = pd.DataFrame({"pre": pre, "post": post}).dropna().reset_index()
    x["pct_increase"] = (x.pre - x.post) / x.post; x["our_rule_sd"] = (x.pre - x.post) / x.subject.map(sd)
    x["cpass_30pct"] = x.pct_increase >= 0.30; x["our_rule"] = x.our_rule_sd >= 0.5
    out["cpass_rule_agreement"] = {"subjects": int(x.subject.nunique()), "cycles": len(x),
                                   "agreement": float((x.cpass_30pct == x.our_rule).mean()),
                                   "cpass_positive_share": float(x.cpass_30pct.mean()), "our_rule_positive_share": float(x.our_rule.mean()),
                                   "note": "pre/post as labelled in C-PASS; 30% mean increase is a simplified C-PASS criterion; our rule = +0.5 of her own SD"}
    (RES / "step4b_cycle_pmdd_real.json").write_text(json.dumps(out, indent=1, default=float))
    log(json.dumps(out, default=float))


if __name__ == "__main__":
    synth(sys.argv[2]) if sys.argv[1] == "synth" else real()
