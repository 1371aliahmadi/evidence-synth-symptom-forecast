"""Phase 15b: the screening model used by the app (questionnaire totals only; phase 15 showed the watch does not help).

Trained on HYPERAKTIV (all adults with the questionnaire totals, not only those with wrist data):
  model "asrs"      : ASRS total (0-72, 18-item adult self-report)
  model "asrs_wurs" : ASRS total + WURS total (WURS-25, 0-100, childhood symptoms, retrospective)
Logistic regression on standardised scores. Reported accuracy = repeated stratified 5-fold cross-validation
(50 repeats) on the same people, with a 95% bootstrap interval over people. The training base rate (share with ADHD)
is stored so the app can re-scale a probability to another setting (prior-odds correction):
  odds_new = odds_model * [prior / (1 - prior)] / [base / (1 - base)].
Group medians and quartiles (ADHD vs clinical controls) are stored for the plain-language reasons.
The app never shows the questionnaire items (copyright); it asks for totals from the official forms.
Usage: python scripts/phase15b_screening_app_model.py
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from bw.config import RES, MODELS, RANDOM_SEED
from bw.loaders import load_hyperaktiv


def cv_auc(X, y, reps=50):
    rs = RepeatedStratifiedKFold(n_splits=5, n_repeats=reps, random_state=RANDOM_SEED)
    P = np.zeros(len(y)); N = np.zeros(len(y))
    for tr, te in rs.split(X, y):
        mu, sd = X[tr].mean(0), X[tr].std(0)
        m = LogisticRegression(C=0.5, max_iter=2000).fit((X[tr] - mu) / sd, y[tr])
        P[te] += m.predict_proba((X[te] - mu) / sd)[:, 1]; N[te] += 1
    P /= N
    rng = np.random.default_rng(RANDOM_SEED); a = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            a.append(roc_auc_score(y[i], P[i]))
    pred = P >= 0.5
    q = pd.qcut(P, 5, labels=False, duplicates="drop")
    cal = [{"mean_predicted": round(float(P[q == k].mean()), 3), "observed": round(float(y[q == k].mean()), 3), "n": int((q == k).sum())}
           for k in sorted(set(q))]
    return {"auroc": round(float(roc_auc_score(y, P)), 3), "ci95": [round(float(np.percentile(a, 2.5)), 3), round(float(np.percentile(a, 97.5)), 3)],
            "sensitivity_at_50": round(float(pred[y == 1].mean()), 3), "specificity_at_50": round(float(1 - pred[y == 0].mean()), 3),
            "calibration": cal}


if __name__ == "__main__":
    info, _, _ = load_hyperaktiv()
    out, summary = {"source": "HYPERAKTIV (Simula), adults referred for psychiatric assessment; ADHD vs clinical controls"}, {}
    for key, cols in [("asrs", ["ASRS"]), ("asrs_wurs", ["ASRS", "WURS"])]:
        d = info[["ADHD"] + cols].dropna()
        X, y = d[cols].values.astype(float), d["ADHD"].values.astype(int)
        mu, sd = X.mean(0), X.std(0)
        m = LogisticRegression(C=0.5, max_iter=2000).fit((X - mu) / sd, y)
        ev = cv_auc(X, y)
        groups = {c: {"adhd_q25_med_q75": [float(v) for v in np.percentile(d.loc[d.ADHD == 1, c], [25, 50, 75])],
                      "control_q25_med_q75": [float(v) for v in np.percentile(d.loc[d.ADHD == 0, c], [25, 50, 75])]} for c in cols}
        out[key] = {"cols": cols, "mu": mu.tolist(), "sd": sd.tolist(), "coef": m.coef_[0].tolist(), "intercept": float(m.intercept_[0]),
                    "base_rate": round(float(y.mean()), 3), "n": int(len(y)), "n_adhd": int(y.sum()), "eval": ev, "groups": groups}
        summary[key] = {"n": int(len(y)), "n_adhd": int(y.sum()), **{k: v for k, v in ev.items()}, "groups": groups}
    joblib.dump(out, MODELS / "screening_hyperaktiv.joblib")
    (RES / "phase15b_screening_app_model.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
