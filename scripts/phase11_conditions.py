"""Phase 11 (v1.4): which other conditions can our data recognise? (OpenMHC / MyHeart Counts labels)

Between-person task: from a person's Apple Watch summary, recognise a condition reported in the study surveys.
Fair question: does the watch add anything beyond AGE and SEX (which already explain much of e.g. hypertension)?
For each target three models are compared with the same people and folds:
  (1) age + sex      (2) watch only      (3) age + sex + watch
Watch features per person (from healthkit_daily, Apple Watch series): median and spread (IQR) of resting HR,
HRV (SDNN), walking HR, stand time, respiratory rate. Basal energy and VO2max are reported separately (column
'..._vo2'): Apple estimates them from the age, sex, weight and height the user entered, so they leak body size.
Models: logistic regression (standardised, missing -> median + indicator). 5-fold stratified cross-validation over
persons, repeated 3 times; AUROC (binary) or R^2 (continuous); paired bootstrap 95% CI of the gain (3) - (1).
Labels are cross-sectional survey/clinical entries; the watch data are not necessarily from the same weeks.
Only aggregates are written. Licence: OpenMHC research-only terms (no raw data leave this computer).
"""
import sys, json, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.metrics import roc_auc_score, r2_score
from bw.config import OPENMHC, RES, RANDOM_SEED

warnings.filterwarnings("ignore")
LAB = OPENMHC / "data" / "labels"
SERIES = ["Watch_RestingHeartRate", "Watch_HeartRateVariabilitySDNN", "Watch_WalkingHeartRateAverage",
          "Watch_StandTime", "Watch_RespiratoryRate", "Watch_BasalEnergyBurned"]


def person_features():
    hk = pd.read_parquet(LAB / "healthkit_daily.parquet")
    hk = hk[hk["label"].isin(SERIES + ["Watch_VO2Max"])]
    hk["value"] = pd.to_numeric(hk["value"], errors="coerce")
    g = hk.groupby(["user_id", "label"])["value"]
    F = pd.concat({"med": g.median(), "iqr": g.quantile(0.75) - g.quantile(0.25), "n": g.count()}, axis=1).unstack("label")
    F.columns = [f"{s}_{l.replace('Watch_', '')}" for s, l in F.columns]
    return F


def targets():
    w = pd.read_parquet(LAB / "labels_wide.parquet").set_index("user_id")
    b = lambda s: s.map({"True": 1, "False": 0, True: 1, False: 0, "1.0": 1, "0.0": 0, 1.0: 1, 0.0: 0})
    T = pd.DataFrame(index=w.index)
    T["age"] = pd.to_numeric(w["age"], errors="coerce")
    T["male"] = w["BiologicalSex"].astype(str).str.lower().map({"male": 1, "female": 0})
    T["Hypertension"] = b(w["Hypertension"]); T["Diabetes"] = b(w["Diabetes"])
    T["Sleep disorder diagnosed"] = b(w["sleep_diagnosis1"])
    T["Cardiovascular disease"] = b(w["cardiovascular_disease"]); T["Atrial fibrillation"] = b(w["Atrial fibrillation (Afib)"])
    T["Heart condition (self-report)"] = b(w["field_heartCondition"])
    bmi = pd.to_numeric(w["BMI_values"], errors="coerce"); T["Obesity (BMI >= 30)"] = (bmi >= 30).astype(float).where(bmi.notna())
    sbp = pd.to_numeric(w["SystolicBloodPressure"], errors="coerce"); T["High systolic BP (>= 130)"] = (sbp >= 130).astype(float).where(sbp.notna())
    T["Low life satisfaction"] = w["satisfiedwith_life"].map({"Low": 1, "Medium": 1, "High": 0, "Very High": 0})
    T["Smoking history"] = b(w["field_smokingHistory"])
    T["BMI (continuous)"] = bmi; T["Systolic BP (continuous)"] = sbp
    return T


def design(df, cols):
    X = df[cols].astype(float)
    miss = X.isna().astype(float).add_suffix("_missing")
    miss = miss.loc[:, miss.std() > 0]
    return pd.concat([X, miss], axis=1)


def cv_scores(X, y, binary, seeds=(0, 1, 2)):
    preds = np.zeros((len(seeds), len(y)))
    for si, s in enumerate(seeds):
        kf = (StratifiedKFold(5, shuffle=True, random_state=RANDOM_SEED + s) if binary else KFold(5, shuffle=True, random_state=RANDOM_SEED + s))
        for tr, te in kf.split(X, y if binary else None):
            Xtr, Xte = X.iloc[tr].copy(), X.iloc[te].copy()
            med = Xtr.median(); Xtr = Xtr.fillna(med); Xte = Xte.fillna(med)
            mu, sd = Xtr.mean(), Xtr.std().replace(0, 1)
            Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
            if binary:
                m = LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced").fit(Xtr, y.iloc[tr])
                preds[si, te] = m.predict_proba(Xte)[:, 1]
            else:
                preds[si, te] = Ridge(alpha=5.0).fit(Xtr, y.iloc[tr]).predict(Xte)
    return preds.mean(axis=0)


def metric(y, p, binary):
    return roc_auc_score(y, p) if binary else r2_score(y, p)


def main():
    F = person_features(); T = targets()
    D = T.join(F, how="inner")
    D = D[D["n_RestingHeartRate"].fillna(0) >= 14]                     # >= 14 days of resting HR
    # main watch set = measured signals only. Basal energy and VO2max are Apple ESTIMATES that use the weight,
    # height, age and sex the user typed in, so they leak body size / age into the model -> reported separately.
    leaky = ("VO2Max", "BasalEnergyBurned")
    watch = [c for c in F.columns if not c.endswith(leaky) and (c.startswith("med_") or c.startswith("iqr_"))]
    vo2 = [c for c in F.columns if c.endswith(leaky) and (c.startswith("med_") or c.startswith("iqr_"))]
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    for tgt in [c for c in T.columns if c not in ("age", "male")]:
        binary = not tgt.endswith("(continuous)")
        d = D[D[tgt].notna() & D["age"].notna() & D["male"].notna()]
        y = d[tgt].astype(float)
        if binary and (y.sum() < 30 or (1 - y).sum() < 30):
            continue
        res = {"target": tgt, "persons": int(len(d)), "cases": int(y.sum()) if binary else None,
               "metric": "AUROC" if binary else "R2"}
        P = {}
        for name, cols in [("age_sex", ["age", "male"]), ("watch", watch), ("age_sex_watch", ["age", "male"] + watch),
                           ("age_sex_watch_vo2", ["age", "male"] + watch + vo2)]:
            P[name] = cv_scores(design(d, cols), y, binary)
            res[name] = round(metric(y, P[name], binary), 3)
        # paired bootstrap of the gain from adding the watch to age + sex
        gains = []
        idx = np.arange(len(y))
        for _ in range(300):
            bsm = rng.choice(idx, len(idx), replace=True)
            yb = y.values[bsm]
            if binary and len(np.unique(yb)) < 2:
                continue
            gains.append(metric(yb, P["age_sex_watch"][bsm], binary) - metric(yb, P["age_sex"][bsm], binary))
        res["gain_watch"] = round(res["age_sex_watch"] - res["age_sex"], 3)
        res["gain_ci95"] = [round(float(np.percentile(gains, 2.5)), 3), round(float(np.percentile(gains, 97.5)), 3)]
        rows.append(res); print(res, flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(RES / "phase11_conditions_openmhc.csv", index=False)
    pd.set_option("display.width", 250); print(R.to_string(index=False))


if __name__ == "__main__":
    main()
