"""Phase 7 (optional): can a wrist model tell a stress session from a workout?
Data: Wearable Device Dataset from Induced Stress and Structured Exercise Sessions (PhysioNet, Empatica E4).
Labels are session-level (STRESS protocol incl. its rest stages / AEROBIC / ANAEROBIC), so 'stress' is noisy.
Windows of 60 s; leave-subject-out cross-validation (GroupKFold). Feature sets:
  A heart rate only  |  B heart rate + motion (what an Apple Watch has)  |  C B + EDA + skin temperature (E4 only)
Key metric: share of exercise windows labelled 'stress' (false stress alarms during workouts).
Basis: our design rule that exercise confounds HR-based stress detection (draft, section 'Linking rules').
"""
import sys, io, json, zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, confusion_matrix
from bw.config import DATASETS, RES, RANDOM_SEED

Z = zipfile.ZipFile(DATASETS / "wearable-device-dataset-1.0.1.zip")
ROOT = "wearable-device-dataset-from-induced-stress-and-structured-exercise-sessions-1.0.1/Wearable_Dataset/"
SKIP = {("STRESS", "f07")}   # PPG/temperature covered (data_constraints.txt)


def read_e4(path, cols=1):
    raw = Z.read(path).decode("latin-1").splitlines()
    if len(raw) < 3:
        return None, None, None
    t0 = pd.Timestamp(raw[0].split(",")[0]); fs = float(raw[1].split(",")[0])
    v = pd.read_csv(io.StringIO("\n".join(raw[2:])), header=None).values[:, :cols].astype(float)
    return t0, fs, v


def windows(folder):
    out = {}
    t_hr, fs_hr, hr = read_e4(folder + "HR.csv")
    t_acc, fs_acc, acc = read_e4(folder + "ACC.csv", 3)
    t_eda, fs_eda, eda = read_e4(folder + "EDA.csv")
    t_tmp, fs_tmp, tmp = read_e4(folder + "TEMP.csv")
    if hr is None or acc is None:
        return pd.DataFrame()
    start = max(t_hr, t_acc); end = min(t_hr + pd.Timedelta(seconds=len(hr) / fs_hr), t_acc + pd.Timedelta(seconds=len(acc) / fs_acc))
    rows = []
    w = start
    while w + pd.Timedelta(seconds=60) <= end:
        def seg(t0, fs, v):
            if v is None: return None
            a = int((w - t0).total_seconds() * fs); b = a + int(60 * fs)
            return v[max(a, 0):max(b, 0)] if b > 0 else None
        h = seg(t_hr, fs_hr, hr); ac = seg(t_acc, fs_acc, acc); e = seg(t_eda, fs_eda, eda); tp = seg(t_tmp, fs_tmp, tmp)
        if h is None or len(h) < 30 or ac is None or len(ac) < 100:
            w += pd.Timedelta(seconds=60); continue
        mag = np.linalg.norm(ac, axis=1) / 64.0
        r = {"hr_mean": h.mean(), "hr_std": h.std(), "hr_slope": np.polyfit(np.arange(len(h)), h[:, 0], 1)[0],
             "acc_mean": mag.mean(), "acc_std": mag.std(), "acc_p90": np.percentile(mag, 90)}
        if e is not None and len(e) > 10:
            r.update({"eda_mean": e.mean(), "eda_std": e.std(), "eda_slope": np.polyfit(np.arange(len(e)), e[:, 0], 1)[0]})
        if tp is not None and len(tp) > 10:
            r.update({"temp_mean": tp.mean(), "temp_slope": np.polyfit(np.arange(len(tp)), tp[:, 0], 1)[0]})
        rows.append(r); w += pd.Timedelta(seconds=60)
    return pd.DataFrame(rows)


allw = []
for prot in ["STRESS", "AEROBIC", "ANAEROBIC"]:
    folders = sorted({"/".join(n.split("/")[:4]) + "/" for n in Z.namelist() if f"Wearable_Dataset/{prot}/" in n and n.endswith("HR.csv")})
    for f in folders:
        sub = f.split("/")[3]
        base = sub.split("_")[0]
        if (prot, base) in SKIP:
            continue
        d = windows(f)
        if len(d):
            d["protocol"] = prot; d["subject"] = base; allw.append(d)
W = pd.concat(allw, ignore_index=True)
W["y"] = W["protocol"].map({"STRESS": 0, "AEROBIC": 1, "ANAEROBIC": 2})
print(W.groupby("protocol").agg(windows=("y", "size"), subjects=("subject", "nunique")))

SETS = {"A: heart rate only": ["hr_mean", "hr_std", "hr_slope"],
        "B: heart rate + motion (Apple Watch-like)": ["hr_mean", "hr_std", "hr_slope", "acc_mean", "acc_std", "acc_p90"],
        "C: + EDA + skin temperature (E4 only)": ["hr_mean", "hr_std", "hr_slope", "acc_mean", "acc_std", "acc_p90",
                                                 "eda_mean", "eda_std", "eda_slope", "temp_mean", "temp_slope"]}
rows = []
gkf = GroupKFold(n_splits=5)
for name, feats in SETS.items():
    pred = np.zeros(len(W), dtype=int)
    for tr, te in gkf.split(W, W.y, W.subject):
        m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, random_state=RANDOM_SEED, verbose=-1)
        m.fit(W.iloc[tr][feats], W.y.iloc[tr]); pred[te] = m.predict(W.iloc[te][feats])
    cm = confusion_matrix(W.y, pred, labels=[0, 1, 2])
    ex = W.y.values > 0
    rows.append({"features": name, "macro_f1": round(f1_score(W.y, pred, average="macro"), 3),
                 "stress_recall": round(cm[0, 0] / cm[0].sum(), 3),
                 "exercise_windows_called_stress": round(float((pred[ex] == 0).mean()), 3),
                 "stress_windows_called_exercise": round(float((pred[W.y.values == 0] > 0).mean()), 3)})
res = pd.DataFrame(rows)
res.to_csv(RES / "phase7_stress_vs_exercise.csv", index=False)
print(res.to_string())
json.dump({"windows": int(len(W)), "subjects": int(W.subject.nunique())}, open(RES / "phase7_summary.json", "w"))
