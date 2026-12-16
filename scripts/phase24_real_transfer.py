"""Phase 24: does what was learned on SYNTHETIC data hold on REAL data? Test of Q1 (harder day tomorrow) on 5 real
datasets. RUNS ONLY ON ALI'S COMPUTER: raw rows never leave it; only aggregate scores are written
(reports/results/phase24_real.json).

Target on every dataset: her/his own hard-day rule tomorrow (worst 20% of the previous 28 rated days and above their
median; the same rule as the synthetic hard_rated), on the dataset's harder-day score (column 'badness', higher = worse:
PMData, LifeSnaps, IFH, OpenMHC as built in data/interim/; fem-state = mean of mood swings, stress, fatigue, fresh entries).
Inputs: TRANSFER features only (composite score history, watch z-scores, missingness, weekday, period log if any),
computed by bw/model/transfer.py exactly as for the synthetic data (checked: identical values).

Models (no model is tuned on real data; all settings are the frozen synthetic ones):
  rule        today's percentile of her score in her previous 28 days (the reference rule)
  S_logistic  logistic trained on synthetic V0 train women (C from phase 23)
  S_lightgbm  LightGBM trained on synthetic V0 train women (phase-23 transfer settings)
  S_gru       1-layer GRU (64) on the last 28 days, trained on synthetic V0, 5 seeds averaged (numpy forward pass)
  R_lodo_*    logistic / LightGBM trained on the OTHER real datasets (leave one dataset out)
  SR_lightgbm LightGBM trained on synthetic + the other real datasets
  R_within    LightGBM trained inside the same dataset on other people (5-fold by person): an in-domain reference
Scores: pooled AUROC over all scored days, 95% interval by bootstrapping people (1,000), median per-person AUROC
(people with >= 10 scored days of both kinds), difference to the rule with its interval.
Runs in short stages (each < 3 min, caches in data/interim/phase24/, which stays on this computer):
  python scripts/phase24_real_transfer.py features <dataset>     (pmdata, lifesnaps, ifh, openmhc_hourly, femstate)
  python scripts/phase24_real_transfer.py synth                  (synthetic-trained models; run once, any computer)
  python scripts/phase24_real_transfer.py predict <dataset> <S|R|W>   S = synthetic models, R = other real + synthetic+real, W = within
  python scripts/phase24_real_transfer.py score <dataset>
  python scripts/phase24_real_transfer.py report                 -> reports/results/phase24_real.json (aggregates only)
  python scripts/phase24_real_transfer.py all                    (everything in one go)
"""
import sys, json, time, warnings
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from bw.model.transfer import transfer_features, add_target, synth_common, COLS
from bw.model import gru_numpy as GN

warnings.filterwarnings("ignore")
t0 = time.time(); log = lambda *x: print(f"[{time.time()-t0:6.0f}s]", *x, flush=True)
DO = ROOT / "data/interim"; RES = ROOT / "reports" / "results"; SYN = ROOT / "data/synthetic" / "v1_5"
PRM = json.load(open(ROOT / "models" / "final" / "params_v1_5.json"))["params"]
FEATS = COLS
MIN_LABELS = 20
RNG = np.random.default_rng(11)


# ------------------------------------------------------------------ real data -> common daily format
def grid(d, key, datecol):
    """one row per person per calendar day between first and last row; day index from 0."""
    out = []
    for pid, g in d.groupby(key, sort=False):
        g = g.sort_values(datecol).drop_duplicates(datecol, keep="last").set_index(datecol)
        idx = pd.date_range(g.index.min(), g.index.max(), freq="D")
        g = g.reindex(idx); g.index.name = datecol; g = g.reset_index()
        g[key] = pid; g["day"] = np.arange(len(g)); out.append(g)
    return pd.concat(out, ignore_index=True)


def load_built(name):
    d = pd.read_parquet(DO / f"daily_{name}.parquet")
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    cnt = d.groupby("person_id")["badness"].count(); d = d[d.person_id.isin(cnt[cnt >= MIN_LABELS].index)]
    sex = d.groupby("person_id")["sex"].first()
    g = grid(d, "person_id", "date")
    out = pd.DataFrame({"person_id": name + "_" + g.person_id.astype(str), "day": g.day, "bad": g.badness,
                        "rhr": g.rhr, "hrv_sdnn": g.hrv, "sleep_min": g.sleep_min, "sleep_onset_h": g.sleep_onset_h,
                        "sleep_eff": g.get("sleep_eff"), "steps": g.steps, "wrist_temp_delta": g.temp_night,
                        "dow": g.date.dt.dayofweek})
    sexmap = {name + "_" + str(k): v for k, v in sex.items()}
    return out, sexmap


def load_femstate():
    keep_argv = sys.argv[:]; sys.argv = [sys.argv[0], "all", "fresh"]
    import phase13_femstate as p13
    sys.argv = keep_argv
    d, _ = p13.load()
    cnt = d.groupby("ps")["mood"].count(); d = d[d.ps.isin(cnt[cnt >= MIN_LABELS].index)].sort_values(["ps", "t"])
    d["day"] = d.groupby("ps").cumcount()
    out = pd.DataFrame({"person_id": "femstate_" + d.ps, "day": d.day, "bad": d["mood"], "rhr": d.rhr, "hrv_sdnn": d.hrv,
                        "sleep_min": d.sleep_min, "sleep_onset_h": np.nan, "sleep_eff": d.sleep_eff, "steps": d.steps,
                        "wrist_temp_delta": d.temp, "bleeding": np.where(d.phase == "Menstrual", "flow", "none"),
                        "weekend": d.is_weekend.astype(float)})
    return out.reset_index(drop=True), {p: "Female" for p in out.person_id.unique()}


# ------------------------------------------------------------------ helpers
def auc(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float); ok = ~np.isnan(y) & ~np.isnan(p)
    return float(roc_auc_score(y[ok], p[ok])) if ok.sum() > 10 and len(set(y[ok])) == 2 else np.nan


def score(E, p, ref=None, nboot=1000):
    """pooled AUROC with a person-bootstrap interval; median per-person AUROC; difference to ref (paired)."""
    y = E.y.to_numpy(); pids = E.person_id.to_numpy(); people = np.unique(pids)
    rows = {q: np.where(pids == q)[0] for q in people}
    boots = [np.concatenate([rows[q] for q in RNG.choice(people, len(people))]) for _ in range(nboot)]
    a = [auc(y[b], p[b]) for b in boots]
    per = [auc(y[r], p[r]) for r in rows.values() if len(r) >= 10]
    res = {"auroc": round(auc(y, p), 4), "ci95": [round(float(np.nanpercentile(a, 2.5)), 4), round(float(np.nanpercentile(a, 97.5)), 4)],
           "per_person_median": round(float(np.nanmedian(per)), 4) if np.isfinite(per).any() else None,
           "people_scored": int(np.isfinite(per).sum())}
    if ref is not None:
        d = [auc(y[b], p[b]) - auc(y[b], ref[b]) for b in boots]
        res["minus_rule"] = round(auc(y, p) - auc(y, ref), 4)
        res["minus_rule_ci95"] = [round(float(np.nanpercentile(d, 2.5)), 4), round(float(np.nanpercentile(d, 97.5)), 4)]
    return res


def m_logistic(C):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), StandardScaler(),
                         LogisticRegression(C=C, max_iter=3000))


def fit_lgb(X, y):
    c = PRM["q1_transfer_lgb"]; return lgb.train(c["params"], lgb.Dataset(X, y), c["iters"])


import os, joblib
NAMES = ["pmdata", "lifesnaps", "ifh", "openmhc_hourly", "femstate"]
MOCK = bool(os.environ.get("BW_MOCK"))
CA = (ROOT / "reports" / "results" / "_mock_phase24") if MOCK else (DO / "phase24")       # real-derived caches stay local
CA.mkdir(parents=True, exist_ok=True)
SM = ROOT / "models/synthetic" / "v1_5"


def raw(name):
    if MOCK:                                              # code test only: synthetic V9a women dressed up as 5 'datasets'
        Pm = pd.read_parquet(ROOT / "data/synthetic" / "V9a" / "persons.parquet"); Dm = pd.read_parquet(ROOT / "data/synthetic" / "V9a" / "daily.parquet")
        i = NAMES.index(name); ids = Pm.person_id.iloc[i * 20:(i + 1) * 20]
        d = synth_common(Pm, Dm[Dm.person_id.isin(ids)])
        if name != "femstate":
            d = d.drop(columns="bleeding")
        d["person_id"] = name + "_" + d.person_id
        return d, {q: "Female" for q in d.person_id.unique()}
    return load_femstate() if name == "femstate" else load_built(name)


def stage_features(name):
    d, sex = raw(name)
    f = add_target(transfer_features(d)).sort_values(["person_id", "day"]).reset_index(drop=True)
    f["dataset"] = name; f["sex"] = f.person_id.map(sex).astype(str)
    f.to_parquet(CA / f"F_{name}.parquet", index=False)
    log(name, "people", f.person_id.nunique(), "scored days", int(f.y.notna().sum()), "hard share", round(float(f.y.mean()), 3))


def synth_rows():
    cache = SYN / "transfer_features.parquet"
    if cache.exists():
        S = pd.read_parquet(cache)
    else:
        P = pd.read_parquet(SYN / "persons.parquet"); D = pd.read_parquet(SYN / "daily.parquet")
        TR = [f"W{i:04d}" for i in range(1, 1401)]
        S = add_target(transfer_features(synth_common(P[P.person_id.isin(TR)], D[D.person_id.isin(TR)])))
        S.to_parquet(cache, index=False)
    return S[(S.day >= 29) & S.y.notna()]


def stage_synth():
    S = synth_rows()
    joblib.dump(m_logistic(PRM["q1_transfer_logistic"]["C"]).fit(S[FEATS], S.y.astype(int)), SM / "p24_S_logistic.joblib")
    fit_lgb(S[FEATS], S.y.astype(int)).save_model(str(SM / "p24_S_lightgbm.txt"))
    log("synthetic models saved", len(S), "rows")


def load_F(name):
    f = pd.read_parquet(CA / f"F_{name}.parquet"); return f, f.y.notna().to_numpy()


def stage_predict(name, part):
    f, keep = load_F(name); E = f[keep].reset_index(drop=True); P = {}
    if part == "S":
        P["rule"] = E.bad_pct.fillna(E.hard_rate_past).fillna(0.2).to_numpy()
        try:                                              # saved model; refit when the scikit-learn version differs
            import sklearn, warnings as _w
            with _w.catch_warnings():
                _w.simplefilter("error"); lr = joblib.load(SM / "p24_S_logistic.joblib")
        except Exception:
            S = synth_rows(); lr = m_logistic(PRM["q1_transfer_logistic"]["C"]).fit(S[FEATS], S.y.astype(int))
        P["S_logistic"] = lr.predict_proba(E[FEATS])[:, 1]
        P["S_lightgbm"] = lgb.Booster(model_file=str(SM / "p24_S_lightgbm.txt")).predict(E[FEATS])
        W = sorted(SM.glob("q1_gru64_L28_transfer_seed*.npz"))
        if W:
            P["S_gru"] = GN.predict_seeds(W, f, keep)
    elif part == "R":
        O = pd.concat([load_F(o)[0] for o in NAMES if o != name], ignore_index=True); O = O[O.y.notna()]
        P["R_lodo_logistic"] = m_logistic(PRM["q1_transfer_logistic"]["C"]).fit(O[FEATS], O.y.astype(int)).predict_proba(E[FEATS])[:, 1]
        P["R_lodo_lightgbm"] = fit_lgb(O[FEATS], O.y.astype(int)).predict(E[FEATS])
        S = synth_rows(); SO = pd.concat([S[FEATS + ["y"]], O[FEATS + ["y"]]], ignore_index=True)
        P["SR_lightgbm"] = fit_lgb(SO[FEATS], SO.y.astype(int)).predict(E[FEATS])
    else:                                                 # W: in-domain reference, other people of the same dataset
        pw = np.full(len(E), np.nan); grp = E.person_id.astype("category").cat.codes
        for tr, te in GroupKFold(min(5, E.person_id.nunique())).split(E, E.y, grp):
            pw[te] = fit_lgb(E.iloc[tr][FEATS], E.iloc[tr].y.astype(int)).predict(E.iloc[te][FEATS])
        P["R_within_lightgbm"] = pw
    pd.DataFrame(P).to_parquet(CA / f"P_{name}_{part}.parquet", index=False)
    log(name, part, "predictions", list(P))


def stage_score(name, nboot=1000):
    f, keep = load_F(name); E = f[keep].reset_index(drop=True)
    P = pd.concat([pd.read_parquet(CA / f"P_{name}_{x}.parquet") for x in "SRW" if (CA / f"P_{name}_{x}.parquet").exists()], axis=1)
    ref = P["rule"].to_numpy()
    res = {"people": int(E.person_id.nunique()), "scored_days": int(len(E)), "hard_share": round(float(E.y.mean()), 3),
           "has_period_log": bool(f.tom_period_1_3.notna().any()), "models": {}}
    for m in P.columns:
        res["models"][m] = score(E, P[m].to_numpy(), None if m == "rule" else ref, nboot)
    women = E.sex.str.lower().str.startswith("f").to_numpy()
    res["women_people"] = int(E.person_id[women].nunique())
    if 0 < women.sum() < len(E):
        res["women_only_auroc"] = {m: round(auc(E.y[women], P[m][women]), 4) for m in P.columns}
    (CA / f"S_{name}.json").write_text(json.dumps(res, indent=1))
    log(name, {m: v["auroc"] for m, v in res["models"].items()})


def stage_report():
    out = {"note": "REAL data, aggregates only. Target: own hard-day rule tomorrow. All settings frozen from synthetic V0; "
                   "nothing tuned on real data.", "datasets": {}}
    for n in NAMES + ["relax"]:                          # relax: tested with models trained on the 5 others
        if (CA / f"S_{n}.json").exists():
            out["datasets"][n] = json.loads((CA / f"S_{n}.json").read_text())
    path = RES / ("phase24_MOCK.json" if MOCK else "phase24_real.json"); path.write_text(json.dumps(out, indent=1))
    log("written", path)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "features":
        stage_features(sys.argv[2])
    elif cmd == "synth":
        stage_synth()
    elif cmd == "predict":
        stage_predict(sys.argv[2], sys.argv[3])
    elif cmd == "score":
        stage_score(sys.argv[2])
    elif cmd == "report":
        stage_report()
    elif cmd == "all":
        for n in NAMES:
            stage_features(n)
        if not (SM / "p24_S_lightgbm.txt").exists():
            stage_synth()
        for n in NAMES:
            for part in "SRW":
                stage_predict(n, part)
            stage_score(n)
        stage_report()
