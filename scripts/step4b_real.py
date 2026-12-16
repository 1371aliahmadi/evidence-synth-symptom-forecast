"""Step 4b, stage 4: Q1a (hard day tomorrow) and Q1b (any hard day in the next 3 days) on 6 REAL datasets, plus the transfer
test (trained on synthetic v1.5 / v1.6 fixed / v1.6 randomised). Runs on Ali's laptop; only aggregate scores are written.
Rules: docs/STEP4B_PLAN.md. Inputs: the same TRANSFER features and real-data cache as phase 24 (data/interim/phase24/F_*.parquet,
made by scripts/phase24_real_transfer.py), so results stay comparable with the earlier real-data results.
Models (no tuning on real data; settings fixed beforehand):
  rule            today's percentile vs her previous 28 days ("like today")
  weekday         her own past hard-day rate on tomorrow's weekday (the real datasets have no period log except fem-state)
  R_logistic      logistic (C from models/final/params_v1_5.json) trained on the OTHER real datasets
  R_lightgbm      LightGBM (phase-24 settings) trained on the OTHER real datasets
  S15_* / S16f_* / S16r_* / S17f_* / S17r_*   logistic and LightGBM trained on synthetic v1.5 / v1.6 / v1.7 (fixed, randomised) train people only
Scores per dataset: AUROC (all scored days) with person-bootstrap 95% CI of the gain over the rule (500 draws), per-person AUROC
median, PR-AUC, Brier, app metric at the warning threshold (80th percentile of the model's predictions on its training rows).
Usage: python scripts/step4b_real.py synth            (train the synthetic models once)
       python scripts/step4b_real.py <dataset>         (pmdata lifesnaps ifh openmhc_hourly femstate relax)
       python scripts/step4b_real.py report
Output: reports/results/step4b_real_<dataset>.json, step4b_real.json (summary + winners)
"""
import sys, json, time, pickle, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from bw.model.transfer import transfer_features, add_target, synth_common, COLS
warnings.filterwarnings("ignore")
t0 = time.time(); log = lambda *x: print(f"[{time.time()-t0:6.0f}s]", *x, flush=True)
CA = ROOT / "data" / "interim" / "phase24"; RES = ROOT / "reports" / "results"; MOD = ROOT / "models" / "step4b"; MOD.mkdir(parents=True, exist_ok=True)
NAMES = ["pmdata", "lifesnaps", "ifh", "openmhc_hourly", "femstate", "relax"]
C = json.load(open(ROOT / "models" / "final" / "params_v1_5.json"))["params"]["q1_transfer_logistic"]["C"]
FEATS = COLS
SYN = {"S15": ROOT / "data/synthetic/v1_5", "S16f": ROOT / "data/synthetic/v1_6_fixed", "S16r": ROOT / "data/synthetic/v1_6_random",
       "S17f": ROOT / "data/synthetic/v1_7_fixed", "S17r": ROOT / "data/synthetic/v1_7_random"}   # v1.7 added 10 Dec (B7)


def any3(F):
    g = F.groupby("person_id")["hard_today"]; nxt = pd.concat([g.shift(-k) for k in (1, 2, 3)], axis=1)
    return nxt.max(axis=1).where(nxt.notna().sum(axis=1) >= 2)


def m_log(): return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), LogisticRegression(C=C, max_iter=3000))
def m_lgb(X, y):
    return lgb.train(dict(objective="binary", verbosity=-1, learning_rate=0.03, num_leaves=15, min_child_samples=100,
                          feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, seed=7), lgb.Dataset(X, y), 400)


def auc(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float); ok = ~np.isnan(y) & ~np.isnan(p)
    return float(roc_auc_score(y[ok], p[ok])) if ok.sum() > 10 and len(set(y[ok])) == 2 else np.nan


def score(E, p, thr, ref=None, nboot=500, seed=0):
    y = E.y.to_numpy(); d = {"auroc": auc(y, p), "pr_auc": float(average_precision_score(y, p)), "base_rate": float(y.mean()),
                             "brier": float(brier_score_loss(y, np.clip(p, 0, 1)))}
    v = [auc(g.y, p[g.index]) for _, g in E.groupby("person_id") if g.y.nunique() == 2 and len(g) >= 10]
    v = [x for x in v if not np.isnan(x)]; d["per_person_auroc"] = float(np.median(v)) if v else np.nan
    if thr is not None:
        f = p >= thr; tp = (f & (y == 1)).sum(); pr = tp / max(f.sum(), 1); rc = tp / max((y == 1).sum(), 1)
        d.update(precision=float(pr), recall=float(rc), f1=float(2 * pr * rc / max(pr + rc, 1e-9)), warnings_per_month=float(f.mean() * 30))
    if ref is not None:
        rng = np.random.default_rng(seed); ids = E.person_id.unique(); idx = {k: v.index.to_numpy() for k, v in E.groupby("person_id")}
        gains = []
        for _ in range(nboot):
            ii = np.concatenate([idx[i] for i in rng.choice(ids, len(ids))]); gains.append(auc(y[ii], p[ii]) - auc(y[ii], ref[ii]))
        g = np.array(gains); g = g[~np.isnan(g)]
        d["gain_vs_rule"] = d["auroc"] - auc(y, ref); d["gain_ci95"] = [float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))]
    return d


def weekday(F):
    """her own past hard-day rate on tomorrow's weekday (past outcomes only)"""
    out = np.full(len(F), np.nan)
    for pid, g in F.groupby("person_id", sort=False):
        h = g.hard_today.to_numpy(); s = g.tom_dow_sin.to_numpy(); c = g.tom_dow_cos.to_numpy()
        dow = np.where(np.isnan(s), -1, np.round(np.arctan2(s, c) / (2 * np.pi) * 7).astype(int) % 7)
        sm, n = {}, {}; r = np.full(len(g), np.nan)
        for i in range(len(g)):
            if n.get(dow[i], 0) >= 3 and dow[i] >= 0: r[i] = sm[dow[i]] / n[dow[i]]
            if i >= 1 and not np.isnan(h[i]) and dow[i - 1] >= 0:
                sm[dow[i - 1]] = sm.get(dow[i - 1], 0) + h[i]; n[dow[i - 1]] = n.get(dow[i - 1], 0) + 1
        out[g.index] = r
    return pd.Series(out, index=F.index).fillna(F.hard_rate_past).fillna(0.2).to_numpy()


def load(name):
    f = pd.read_parquet(CA / f"F_{name}.parquet").sort_values(["person_id", "day"]).reset_index(drop=True)
    f["y_t1"] = f["y"]; f["y_any3"] = any3(f); return f


def stage_synth():
    for key, src in SYN.items():
        P = pd.read_parquet(src / "persons.parquet"); D = pd.read_parquet(src / "daily.parquet")
        n = P.person_id.str[1:].astype(int); tr = P[((P.person_id.str[0] == "W") & (n <= 1400)) | ((P.person_id.str[0] == "M") & (n <= 700))]
        S = add_target(transfer_features(synth_common(tr, D[D.person_id.isin(tr.person_id)]))).sort_values(["person_id", "day"]).reset_index(drop=True)
        S["y_t1"] = S["y"]; S["y_any3"] = any3(S); S = S[S.day >= 29]
        for task in ("t1", "any3"):
            s = S[S[f"y_{task}"].notna()]; X, y = s[FEATS], s[f"y_{task}"].astype(int)
            lr = m_log().fit(X, y); gb = m_lgb(X, y)
            pickle.dump({"logistic": lr, "lightgbm": gb.model_to_string(), "thr_lr": float(np.percentile(lr.predict_proba(X)[:, 1], 80)),
                         "thr_gb": float(np.percentile(gb.predict(X), 80))}, open(MOD / f"real_{key}_{task}.pkl", "wb"))
            log(key, task, "rows", len(s))


def stage_dataset(name):
    out = {}
    E0 = load(name); O0 = pd.concat([load(o) for o in NAMES if o != name], ignore_index=True)
    for task in ("t1", "any3"):
        yc = f"y_{task}"; E = E0[E0[yc].notna()].reset_index(drop=True).assign(y=lambda d: d[yc].astype(int))
        O = O0[O0[yc].notna()]; X, y = O[FEATS], O[yc].astype(int)
        rule = E.bad_pct.fillna(E.hard_rate_past).fillna(0.2).to_numpy()
        P = {"rule": (rule, np.percentile(rule, 80)), "weekday": (weekday(E), None)}
        lr = m_log().fit(X, y); P["R_logistic"] = (lr.predict_proba(E[FEATS])[:, 1], np.percentile(lr.predict_proba(X)[:, 1], 80))
        gb = m_lgb(X, y); P["R_lightgbm"] = (gb.predict(E[FEATS]), np.percentile(gb.predict(X), 80))
        for key in SYN:
            f = MOD / f"real_{key}_{task}.pkl"
            if f.exists():
                m = pickle.load(open(f, "rb"))
                P[f"{key}_logistic"] = (m["logistic"].predict_proba(E[FEATS])[:, 1], m["thr_lr"])
                P[f"{key}_lightgbm"] = (lgb.Booster(model_str=m["lightgbm"]).predict(E[FEATS]), m["thr_gb"])
        out[task] = {"people": int(E.person_id.nunique()), "rows": len(E),
                     "models": {k: score(E, p, thr, None if k == "rule" else rule, seed=1) for k, (p, thr) in P.items()}}
        log(name, task, {k: round(v["auroc"], 3) for k, v in out[task]["models"].items()})
    (RES / f"step4b_real_{name}.json").write_text(json.dumps(out, indent=1, default=float))


def report():
    R = {n: json.loads((RES / f"step4b_real_{n}.json").read_text()) for n in NAMES if (RES / f"step4b_real_{n}.json").exists()}
    summary = {"datasets": list(R), "tasks": {}}
    for task in ("t1", "any3"):
        models = sorted({m for r in R.values() for m in r[task]["models"]})
        tab = {m: {n: R[n][task]["models"][m]["auroc"] for n in R if m in R[n][task]["models"]} for m in models}
        gain = {m: {n: R[n][task]["models"][m].get("gain_vs_rule") for n in R if m in R[n][task]["models"]} for m in models if m != "rule"}
        sig = {m: sum(1 for n in R if m in R[n][task]["models"] and R[n][task]["models"][m].get("gain_ci95", [0])[0] > 0) for m in gain}
        mean_gain = {m: float(np.nanmean([v for v in g.values() if v is not None])) for m, g in gain.items()}
        phone = [m for m in mean_gain if m.endswith(("logistic", "lightgbm"))]
        summary["tasks"][task] = {"auroc": tab, "gain_vs_rule": gain, "datasets_with_ci_above_0": sig, "mean_gain": mean_gain,
                                  "winner": max(phone, key=lambda m: mean_gain[m])}
    (RES / "step4b_real.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps({t: {"winner": v["winner"], "mean_gain": {k: round(x, 4) for k, x in sorted(v["mean_gain"].items(), key=lambda kv: -kv[1])},
                          "datasets_with_ci_above_0": v["datasets_with_ci_above_0"]} for t, v in summary["tasks"].items()}, indent=1))


if __name__ == "__main__":
    w = sys.argv[1]
    stage_synth() if w == "synth" else report() if w == "report" else stage_dataset(w)
