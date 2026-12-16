"""Phase 15: ADHD screening from questionnaire + attention test + wrist data (HYPERAKTIV), people kept out of training.

Ali's original idea: a short questionnaire / test + wearable data -> "this person might have ADHD with X% probability,
because ...". HYPERAKTIV (Simula) has 103 adults referred for psychiatric assessment: 51 diagnosed with ADHD, 52
clinical controls (other diagnoses such as bipolar, depression, anxiety). Per person:
  questionnaires : ASRS (adult ADHD self-report, total), WURS (childhood ADHD symptoms, retrospective)
  attention test : CPT-II (Conners Continuous Performance Test, ~14 min): general T-scores for omissions, commissions,
                   hit reaction time, its standard error, variability, d', perseverations
  wrist          : ~7 days minute activity (actigraph) -> mean, SD, zero minutes, night activity, day-to-day CV,
                   IS, IV, M10, L5, RA (as phase 6); ~21 h heartbeat intervals -> mean HR, RMSSD
  background     : age group, sex
Caveats (must travel with every number): the ASRS/WURS may have informed the clinical diagnosis (circularity); the
sample is 50% ADHD (a clinic, not the general population), so probabilities must be re-scaled for other settings;
the actigraph is not an Apple Watch (counts vs steps).
Method: logistic regression (standardised, C = 0.5), median imputation inside each training fold, repeated stratified
5-fold cross-validation (50 repeats) -> each person's average out-of-fold probability; AUROC with a 95% bootstrap
interval over people; paired bootstrap difference vs the questionnaire-only model; calibration in 5 groups;
sensitivity / specificity at 50%. Final model coefficients (fit on everyone) give the "because" part.
Usage: python scripts/phase15_screening.py
"""
import sys, json, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, zipfile
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from bw.config import DATASETS, RES, RANDOM_SEED
from bw.loaders import load_hyperaktiv

warnings.filterwarnings("ignore")


def activity_features(s):                      # same as scripts/phase6_adhd.py
    s = s.sort_index(); s = s[~s.index.duplicated()]
    h = s.resample("h").mean().dropna()
    if len(h) < 48:
        return {}
    prof = h.groupby(h.index.hour).mean(); n, mean = len(h), h.mean()
    IS = (n * ((prof - mean) ** 2).sum()) / (24 * ((h - mean) ** 2).sum())
    IV = (n * (np.diff(h.values) ** 2).sum()) / ((n - 1) * ((h - mean) ** 2).sum())
    M10 = pd.concat([prof, prof]).rolling(10).mean().iloc[9:33].max()
    L5 = pd.concat([prof, prof]).rolling(5).mean().iloc[4:28].min()
    night = s[(s.index.hour >= 0) & (s.index.hour < 6)]; day = s.resample("D").mean()
    return {"w_mean_activity": s.mean(), "w_sd_activity": s.std(), "w_share_zero_minutes": (s == 0).mean(),
            "w_night_activity": night.mean(), "w_day_to_day_cv": day.std() / day.mean() if day.mean() else np.nan,
            "w_IS": IS, "w_IV": IV, "w_M10": M10, "w_L5": L5, "w_RA": (M10 - L5) / (M10 + L5) if (M10 + L5) else np.nan}


def rr_features(rr):
    rr = rr[(rr > 300) & (rr < 2000)]
    if len(rr) < 500:
        return {}
    d = np.diff(rr); ok = np.abs(d) < 0.2 * rr[:-1]
    return {"w_mean_hr": 60000 / rr.mean(), "w_rmssd": float(np.sqrt(np.mean(d[ok] ** 2)))}


CPT = {"General TScore Omissions": "cpt_omissions", "General TScore Commissions": "cpt_commissions",
       "General TScore HitRT": "cpt_hit_rt", "General TScore HitSE": "cpt_hit_rt_se", "General TScore VarSE": "cpt_variability",
       "General TScore DPrime": "cpt_dprime", "General TScore Perseverations": "cpt_perseverations"}


def build():
    info, act, rr = load_hyperaktiv()
    z = zipfile.ZipFile(DATASETS / "hyperaktiv.zip")
    c = pd.read_csv(z.open("CPT_II_ConnersContinuousPerformanceTest.csv"), sep=";")
    c = c[["ID"] + list(CPT) + ["Adhd Confidence Index"]].rename(columns={**CPT, "Adhd Confidence Index": "cpt_own_adhd_index"})
    rows = []
    for _, r in info.iterrows():
        pid = int(r["ID"]); f = {"ID": pid}
        if pid in act: f.update(activity_features(act[pid]))
        if pid in rr: f.update(rr_features(rr[pid]))
        rows.append(f)
    W = pd.DataFrame(rows)
    d = info[["ID", "ADHD", "SEX", "AGE", "ASRS", "WURS"]].merge(W, on="ID", how="left").merge(c, on="ID", how="left")
    return d


def cv_probs(X, y, reps=50):
    rs = RepeatedStratifiedKFold(n_splits=5, n_repeats=reps, random_state=RANDOM_SEED)
    P = np.zeros(len(y)); N = np.zeros(len(y))
    for tr, te in rs.split(X, y):
        med = X.iloc[tr].median(); Xtr = X.iloc[tr].fillna(med); Xte = X.iloc[te].fillna(med)
        mu, sd = Xtr.mean(), Xtr.std().replace(0, 1).fillna(1)
        m = LogisticRegression(C=0.5, max_iter=3000).fit((Xtr - mu) / sd, y[tr])
        P[te] += m.predict_proba((Xte - mu) / sd)[:, 1]; N[te] += 1
    return P / N


def boot_auc(y, p, p0=None, n=2000):
    rng = np.random.default_rng(RANDOM_SEED); a, dif = [], []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2: continue
        a.append(roc_auc_score(y[i], p[i]))
        if p0 is not None: dif.append(a[-1] - roc_auc_score(y[i], p0[i]))
    out = {"ci95": [round(float(np.percentile(a, 2.5)), 3), round(float(np.percentile(a, 97.5)), 3)]}
    if p0 is not None:
        dif = np.array(dif)
        out.update({"diff_ci95": [round(float(np.percentile(dif, 2.5)), 3), round(float(np.percentile(dif, 97.5)), 3)],
                    "share_boot_better": round(float((dif > 0).mean()), 3)})
    return out


if __name__ == "__main__":
    d = build()
    watch = [c for c in d.columns if c.startswith("w_")]
    cpt = list(CPT.values())
    sets = {"age + sex": ["AGE", "SEX"],
            "ASRS (adult questionnaire)": ["ASRS"],
            "ASRS + WURS (two questionnaires)": ["ASRS", "WURS"],
            "CPT-II attention test": cpt,
            "CPT-II own ADHD index": ["cpt_own_adhd_index"],
            "watch only (activity + heart)": watch,
            "watch + age + sex": watch + ["AGE", "SEX"],
            "ASRS + watch": ["ASRS"] + watch,
            "ASRS + WURS + watch": ["ASRS", "WURS"] + watch,
            "ASRS + WURS + CPT-II": ["ASRS", "WURS"] + cpt,
            "ASRS + WURS + CPT-II + watch": ["ASRS", "WURS"] + cpt + watch}
    # common sample: people with both questionnaires, the CPT-II and wrist activity
    keep = d[["ASRS", "WURS"]].notna().all(axis=1) & d[cpt].notna().all(axis=1) & d["w_mean_activity"].notna()
    S = d[keep].reset_index(drop=True); y = S["ADHD"].values
    info = {"people_total": int(len(d)), "people_common_sample": int(len(S)), "adhd_in_sample": int(y.sum()),
            "controls_in_sample": int((1 - y).sum()), "with_heart_data": int(S["w_mean_hr"].notna().sum())}
    probs, rows = {}, []
    for name, f in sets.items():
        probs[name] = cv_probs(S[f].astype(float), y)
    ref = probs["ASRS + WURS (two questionnaires)"]
    for name, p in probs.items():
        pred = (p >= 0.5).astype(int)
        r = {"inputs": name, "auroc": round(float(roc_auc_score(y, p)), 3), **boot_auc(y, p, None if name.startswith("ASRS + WURS (") else ref),
             "sensitivity_at_50": round(float(pred[y == 1].mean()), 3), "specificity_at_50": round(float(1 - pred[y == 0].mean()), 3)}
        rows.append(r)
    R = pd.DataFrame(rows)
    # calibration of the questionnaire model and the full model (5 groups by predicted probability)
    cal = []
    for name in ["ASRS + WURS (two questionnaires)", "ASRS + WURS + CPT-II + watch"]:
        q = pd.qcut(probs[name], 5, labels=False, duplicates="drop")
        for k in sorted(set(q)):
            cal.append({"inputs": name, "group": int(k) + 1, "mean_predicted": round(float(probs[name][q == k].mean()), 3),
                        "observed_adhd": round(float(y[q == k].mean()), 3), "n": int((q == k).sum())})
    # the 'because' part: standardised coefficients of the full model, fit on everyone
    f = sets["ASRS + WURS + CPT-II + watch"]; X = S[f].astype(float); X = X.fillna(X.median())
    m = LogisticRegression(C=0.5, max_iter=3000).fit((X - X.mean()) / X.std().replace(0, 1), y)
    coef = pd.Series(m.coef_[0], index=f).sort_values(key=np.abs, ascending=False).round(3)
    out = {"sample": info, "models": rows, "calibration": cal, "full_model_std_coefficients": coef.to_dict()}
    (RES / "phase15_screening_hyperaktiv.json").write_text(json.dumps(out, indent=1))
    R.to_csv(RES / "phase15_screening_hyperaktiv.csv", index=False)
    pd.set_option("display.width", 250)
    print(info); print(R.to_string(index=False)); print(pd.DataFrame(cal).to_string(index=False)); print(coef.head(12).to_string())
