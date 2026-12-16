"""Phase 12 (v1.4 extension): build and check the health-flag engine on all data we have.

Parts (run: python scripts/phase12_flags_validate.py <cpass|cycles|med|models|hyperaktiv|all>):
  cpass       our Python C-PASS vs the reference output of the cpass R package (PMDD_data, 20 people), and how well
              the app's 5 check-in items reproduce the full 24-item result
  cycles      FIGO 2018 cycle rules on the Creighton cycle-length data (581 women)
  med         medication heart-rate check: false alarms at random dates and detection of added rises (+3/+5/+8/+10 bpm)
              in REAL Apple Watch resting heart rate series (OpenMHC hourly table)
  models      calibrated logistic models for 'sleep disorder' and 'high blood pressure' (OpenMHC), with features the
              app can compute from an Apple Health export; saved to models/flags_openmhc.joblib (never share)
  hyperaktiv  can watch data flag depression / anxiety (HADS >= 8) in psychiatric patients? (why we use questionnaires)
Only aggregates are written.
"""
import sys, json, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from bw.config import DATA_OUT, RES, MODELS, RANDOM_SEED, DATASETS
from bw import flags as F

warnings.filterwarnings("ignore")
OUT = {}


# ------------------------------------------------------------------------------------------------ C-PASS
REF = {  # subject: (Ncycles_tot, Ncycles, N_PMDD, N_MRMD, N_PME) from the cpass R package vignette
    2: (2, 2, 2, 2, 2), 15: (1, 1, None, None, None), 17: (2, 2, 0, 1, 0), 21: (2, 2, 0, 0, 0), 25: (2, 2, 0, 2, 1),
    27: (2, 2, 0, 1, 1), 33: (1, 1, None, None, None), 36: (2, 2, 1, 1, 1), 44: (2, 2, 1, 1, 1), 47: (3, 3, 1, 1, 1),
    48: (1, 1, None, None, None), 49: (2, 2, 0, 1, 0), 60: (1, 1, None, None, None), 95: (1, 1, None, None, None),
    117: (2, 2, 1, 1, 2), 122: (3, 3, 0, 2, 1), 147: (2, 2, 1, 1, 1), 158: (2, 2, 1, 2, 2), 162: (2, 2, 2, 2, 2),
    178: (2, 2, 2, 2, 2)}


def part_cpass():
    d = pd.read_csv(DATASETS / "cpass_PMDD" / "PMDD_data.csv")
    for c in ["subject", "cycle", "day", "item"]:
        d[c] = d[c].astype(int)
    cyc, subj = F.cpass(d)
    subj = subj.set_index("subject")
    match = 0; rows = []
    for s, ref in REF.items():
        r = subj.loc[s]
        mine = (int(r.Ncycles_tot), int(r.Ncycles), *[None if pd.isna(r[k]) else int(r[k]) for k in ("N_PMDD", "N_MRMD", "N_PME")])
        ok = mine == ref; match += ok
        rows.append({"subject": s, "ours": mine, "reference": ref, "match": ok, "dx": r.dx})
    dx_counts = subj["dx"].value_counts(dropna=False).to_dict()
    # app subset: only the 5 items the check-in asks (DRSP 1, 4, 10, 11, 16)
    cyc5, subj5 = F.cpass(d[d["item"].isin(F.APP_TO_DRSP.values())])
    full = subj["dx"].isin(["PMDD", "MRMD"]); sub = subj5.set_index("subject")["dx"].isin(["PMDD", "MRMD"])
    both = subj["dx"].notna()
    agree = int((full[both] == sub.reindex(full.index)[both]).sum())
    tp = int((full[both] & sub.reindex(full.index)[both]).sum()); fn = int((full[both] & ~sub.reindex(full.index)[both]).sum())
    fp = int((~full[both] & sub.reindex(full.index)[both]).sum())
    OUT["cpass"] = {"subjects": len(REF), "exact_match_with_R_package": int(match), "dx_counts": {str(k): int(v) for k, v in dx_counts.items()},
                    "app_5_items_vs_full_24": {"subjects_with_dx": int(both.sum()), "agree": agree,
                                               "flagged_by_both": tp, "missed_by_app": fn, "extra_by_app": fp}}
    pd.DataFrame(rows).to_csv(RES / "phase12_cpass_check.csv", index=False)
    print(json.dumps(OUT["cpass"], indent=1))


# ------------------------------------------------------------------------------------------------ cycles (FIGO)
def part_cycles():
    c = pd.read_csv(DATASETS / "CrMcyclelength_share.csv", encoding="utf-8-sig")
    c = c[c["conception_cycle"].astype(str).str.lower() != "yes"]
    res = {"women_with_3plus_cycles": 0, "flag_irregular_or_unusual": 0, "flag_freq": 0, "flag_spread": 0, "borderline_8_9": 0}
    for _, w in c.groupby("new_id"):
        L = w.sort_values("cycle_number")["cycle_length"].dropna().astype(int).tolist()
        L = [x for x in L if 10 <= x <= 120]
        if len(L) < 3:
            continue
        res["women_with_3plus_cycles"] += 1
        f = F.cycle_flags(L)
        names = [x["condition"] for x in f]
        if "Irregular or unusual cycles" in names:
            res["flag_irregular_or_unusual"] += 1
            r = " ".join(f[0]["reasons"])
            res["flag_freq"] += "typical cycle" in r; res["flag_spread"] += "varied from" in r
        if "Cycle variation at the upper normal limit" in names:
            res["borderline_8_9"] += 1
    n = res["women_with_3plus_cycles"]
    res["share_flagged"] = round(res["flag_irregular_or_unusual"] / n, 3)
    OUT["cycles"] = res; print(res)


# ------------------------------------------------------------------------------------------------ medication HR
def part_med(n_trials=4, seed=0):
    rng = np.random.default_rng(RANDOM_SEED + seed)
    d = pd.read_parquet(DATA_OUT / "daily_openmhc_hourly.parquet", columns=["person_id", "date", "rhr"]).dropna()
    persons = [p for p, g in d.groupby("person_id") if len(g) >= 90]
    res = {"persons": len(persons)}
    for add in [0, 3, 5, 8, 10]:
        hits = tot = 0
        for p in persons:
            s = d[d.person_id == p].set_index("date")["rhr"].sort_index()
            s = s[~s.index.duplicated()]
            for _ in range(n_trials):
                lo, hi = s.index[0] + pd.Timedelta(days=60), s.index[-1] - pd.Timedelta(days=17)
                if lo >= hi:
                    break
                t = lo + pd.Timedelta(days=int(rng.integers(0, (hi - lo).days + 1)))
                x = s.copy(); x[x.index >= t + pd.Timedelta(days=1)] += add
                f = F.med_change_flag(x, t)
                if f is None and (len(x[(x.index >= t - pd.Timedelta(days=14)) & (x.index < t)]) < 7 or
                                  len(x[(x.index >= t + pd.Timedelta(days=3)) & (x.index <= t + pd.Timedelta(days=16))]) < 7):
                    continue
                tot += 1; hits += f is not None
        res[f"flag_rate_add_{add}bpm"] = round(hits / max(tot, 1), 3); res[f"tests_{add}"] = tot
    OUT["med"] = res; print(res)


# ------------------------------------------------------------------------------------------------ models
def part_models():
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score, brier_score_loss
    import phase11_conditions as P
    Fe = P.person_features(); T = P.targets()
    D = T.join(Fe, how="inner"); D = D[D["n_RestingHeartRate"].fillna(0) >= 14]
    watch = [c for c in Fe.columns if not c.endswith(("VO2Max", "BasalEnergyBurned")) and (c.startswith("med_") or c.startswith("iqr_"))]
    cols = ["age", "male"] + watch
    saved, rep = {}, {}
    for tgt, key in [("Sleep disorder diagnosed", "sleep_disorder"), ("Hypertension", "hypertension")]:
        d = D[D[tgt].notna() & D.age.notna() & D.male.notna()]
        X = d[cols].astype(float); y = d[tgt].astype(int).values
        med = X.median(); Xf = X.fillna(med); mu, sd = Xf.mean(), Xf.std().replace(0, 1); Z = ((Xf - mu) / sd).values
        p = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=RANDOM_SEED).split(Z, y):
            m = LogisticRegression(C=0.5, max_iter=3000).fit(Z[tr], y[tr])   # no class weights -> honest probabilities
            p[te] = m.predict_proba(Z[te])[:, 1]
        bins = pd.qcut(p, 5, labels=False, duplicates="drop")
        cal = pd.DataFrame({"p": p, "y": y, "b": bins}).groupby("b").agg(predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size")).round(3)
        rep[key] = {"persons": int(len(y)), "cases": int(y.sum()), "base_rate": round(float(y.mean()), 3),
                    "cv_auroc": round(float(roc_auc_score(y, p)), 3), "cv_brier": round(float(brier_score_loss(y, p)), 4),
                    "brier_of_base_rate": round(float(brier_score_loss(y, np.full(len(y), y.mean()))), 4),
                    "calibration_quintiles": cal.reset_index(drop=True).to_dict(orient="list")}
        final = LogisticRegression(C=0.5, max_iter=3000).fit(Z, y)
        saved[key] = {"cols": cols, "median": med.to_dict(), "mu": mu.to_dict(), "sd": sd.to_dict(),
                      "coef": dict(zip(cols, final.coef_[0])), "intercept": float(final.intercept_[0]),
                      "auroc_cv": rep[key]["cv_auroc"], "base_rate": rep[key]["base_rate"], "persons": rep[key]["persons"]}
    MODELS.mkdir(exist_ok=True)
    joblib.dump(saved, MODELS / "flags_openmhc.joblib")
    OUT["models"] = rep; print(json.dumps(rep, indent=1))


# ------------------------------------------------------------------------------------------------ HYPERAKTIV
def part_hyperaktiv():
    import zipfile, io
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import LeaveOneOut, cross_val_predict
    from sklearn.metrics import roc_auc_score
    z = zipfile.ZipFile(DATASETS / "hyperaktiv.zip")
    info = pd.read_csv(io.BytesIO(z.read("patient_info.csv")), sep=None, engine="python").set_index("ID")
    feats = pd.read_csv(io.BytesIO(z.read("features.csv")), sep=None, engine="python").set_index("ID")
    keep = [c for c in feats.columns if c.startswith("ACC__") and c.split("__")[1] in
            ("mean", "median", "standard_deviation", "variation_coefficient", "skewness", "kurtosis")]
    hr = {}
    for n in z.namelist():
        if n.startswith("hrv_data/patient_hr_") and n.endswith(".csv"):
            pid = int(n.split("_")[-1].split(".")[0])
            r = pd.read_csv(io.BytesIO(z.read(n)), sep=None, engine="python")["HRV"]
            r = r[(r > 300) & (r < 2000)]                       # RR interval in ms
            if len(r) > 1000:
                bpm = 60000 / r
                hr[pid] = {"hr_mean": bpm.mean(), "hr_sd": bpm.std(), "rmssd": np.sqrt(np.mean(np.diff(r.values) ** 2))}
    X = feats[keep].join(pd.DataFrame(hr).T, how="left").join(info[["AGE", "SEX"]], how="inner")
    res = {}
    for tgt in ["HADS_D", "HADS_A"]:
        y = (info.loc[X.index, tgt] >= 8).astype(int)
        ok = info.loc[X.index, tgt].notna()
        Xi = X[ok].fillna(X[ok].median()); yi = y[ok]
        Xi = (Xi - Xi.mean()) / Xi.std().replace(0, 1)
        out = {}
        for name, cols in [("age_sex", ["AGE", "SEX"]), ("age_sex_watch", list(Xi.columns))]:
            p = cross_val_predict(LogisticRegression(C=0.3, max_iter=3000), Xi[cols], yi, cv=LeaveOneOut(), method="predict_proba")[:, 1]
            out[name] = round(float(roc_auc_score(yi, p)), 3)
        res[tgt + ">=8"] = {"patients": int(len(yi)), "cases": int(yi.sum()), **out}
    OUT["hyperaktiv"] = res; print(res)


if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else "all"
    parts = {"cpass": part_cpass, "cycles": part_cycles, "med": part_med, "models": part_models, "hyperaktiv": part_hyperaktiv}
    for k, f in parts.items():
        if a in (k, "all"):
            f()
            prev = json.loads((RES / "phase12_flags_validation.json").read_text()) if (RES / "phase12_flags_validation.json").exists() else {}
            prev.update(OUT); (RES / "phase12_flags_validation.json").write_text(json.dumps(prev, indent=1, default=str))
