"""Q1 app model: logistic regression trained on ALL 6 real datasets, exported as plain JSON for the phone (iOS).

Same pipeline as R_lodo_logistic in phase 24 (median imputer + missing indicators -> standard scaler -> logistic, C from
params_v1_5.json), now fitted on every real dataset together (its out-of-dataset accuracy is the LODO result in
reports/results/phase24_real.json). Runs where the real-data caches are (data/interim/phase24/F_*.parquet, local only).
Only model numbers leave the computer: medians, means, scales, coefficients (aggregates, no rows).

Writes:
  models/app_q1_logistic.json          model for the phone (feature list, imputation, scaling, weights)
  models/app_q1_golden.json            SYNTHETIC test cases: raw daily inputs of 2 synthetic women + expected features
                                       and probabilities, so the iOS code can be unit-tested against Python
Usage: python scripts/export_app_model.py
"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from bw.model.transfer import transfer_features, add_target, synth_common, COLS, TW

PRM = json.load(open(ROOT / "models" / "final" / "params_v1_5.json"))["params"]
C = PRM["q1_transfer_logistic"]["C"]
NAMES = ["pmdata", "lifesnaps", "ifh", "openmhc_hourly", "femstate", "relax"]
CA = ROOT / "data/interim" / "phase24"; OUT = ROOT / "models"; OUT.mkdir(exist_ok=True)

F = pd.concat([pd.read_parquet(CA / f"F_{n}.parquet", columns=["person_id", "y"] + COLS) for n in NAMES], ignore_index=True)
F = F[F.y.notna()]
pipe = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), StandardScaler(),
                     LogisticRegression(C=C, max_iter=5000)).fit(F[COLS], F.y.astype(int))
imp, sc, lr = pipe.named_steps["simpleimputer"], pipe.named_steps["standardscaler"], pipe.named_steps["logisticregression"]
ind = [COLS[i] for i in imp.indicator_.features_]                     # features that get a 'was missing' input
names = COLS + [f"{c}__missing" for c in ind]
model = {
    "name": "brain_weather_q1_hard_tomorrow_logistic", "version": "1.0",
    "trained_on": {n: int((F.person_id.str.startswith(n + "_")).sum()) if n != "relax" else None for n in NAMES},
    "training_rows": int(len(F)), "training_people": int(F.person_id.nunique()), "C": C,
    "target": "her own hard-day rule tomorrow: tomorrow's check-in score in the worst 20% of her previous 28 days and above their median",
    "how_to_predict": ["x = features in the order of 'features' (NaN where missing)",
                       "for each feature in 'missing_indicators': append 1.0 if x[f] is NaN else 0.0",
                       "replace NaN in x by 'impute_median'",
                       "z = (x_all - scaler_mean) / scaler_scale   (x_all = x followed by the indicators)",
                       "p = 1 / (1 + exp(-(intercept + sum(coef * z))))"],
    "features": COLS, "missing_indicators": ind, "inputs_in_order": names,
    "impute_median": [float(v) for v in imp.statistics_],
    "scaler_mean": [float(v) for v in sc.mean_], "scaler_scale": [float(v) for v in sc.scale_],
    "coef": [float(v) for v in lr.coef_[0]], "intercept": float(lr.intercept_[0]),
    "reasons": "contribution of input i = coef[i] * z[i]; show the 2-3 largest positive ones in plain words",
    "accuracy_note": "Tested by leaving each dataset out (phase 24, R_lodo_logistic): AUROC 0.60-0.79, above the simple "
                     "rule on all 6 datasets, clearly on 3. Research prototype, not a medical device.",
}
model["trained_on"]["relax"] = int((F.person_id.str.startswith("relax")).sum())
(OUT / "app_q1_logistic.json").write_text(json.dumps(model, indent=1))


def predict_json(m, X):
    X = X[m["features"]].to_numpy(float)
    miss = np.column_stack([np.isnan(X[:, m["features"].index(c)]).astype(float) for c in m["missing_indicators"]]) \
        if m["missing_indicators"] else np.zeros((len(X), 0))
    X = np.where(np.isnan(X), np.array(m["impute_median"]), X)
    Z = (np.hstack([X, miss]) - np.array(m["scaler_mean"])) / np.array(m["scaler_scale"])
    return 1 / (1 + np.exp(-(m["intercept"] + Z @ np.array(m["coef"]))))


# the JSON recipe must give the same answer as scikit-learn
chk = F.sample(5000, random_state=0)
d = np.abs(predict_json(model, chk) - pipe.predict_proba(chk[COLS])[:, 1]).max()
assert d < 1e-9, d

# golden test cases from SYNTHETIC women only (no real rows leave the computer)
SYN = ROOT / "data/synthetic" / "v1_5"
P = pd.read_parquet(SYN / "persons.parquet"); D = pd.read_parquet(SYN / "daily.parquet")
cases = []
for w in ["W1710", "W1705"]:
    raw = synth_common(P, D[D.person_id == w]).sort_values("day")
    raw = raw[raw.day <= 70].reset_index(drop=True)
    Fw = add_target(transfer_features(raw))
    pw = predict_json(model, Fw)
    cases.append({"person_id": w, "note": "SYNTHETIC woman from the simulator v1.5",
                  "daily_input": json.loads(raw.assign(day=raw.day.astype(int)).to_json(orient="records")),
                  "expected": [{"day": int(r.day), "features": {c: (None if pd.isna(getattr(r, c)) else float(getattr(r, c)))
                                                               for c in COLS}, "p_hard_tomorrow": float(p)}
                               for r, p in zip(Fw.itertuples(index=False), pw) if r.day >= 30]})
(OUT / "app_q1_golden.json").write_text(json.dumps({"input_columns": ["person_id", "day", "bad"] + TW + ["bleeding", "dow"],
    "bad": "minus the mean of the 5 check-in items mood, calm, energy, focus, task_start (1-5); NaN if no check-in",
    "dow": "weekday of that day, 0 = Monday", "tolerance": 1e-6, "cases": cases}, indent=1))
top = sorted(zip(names, model["coef"]), key=lambda t: -abs(t[1]))[:12]
print("rows", len(F), "people", F.person_id.nunique(), "json-vs-sklearn max diff", d)
print("largest weights:"); [print(f"  {n:28s} {c:+.3f}") for n, c in top]
