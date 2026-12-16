"""Step 3f (v1.7, 10 Dec 2026): calibrate the day-to-day persistence of cramps and breast tenderness and their same-day link,
so the generated 0/1/2 answers reproduce the fem-state within-person r's measured by scripts/step3e_femstate_sorebreasts.py.
SYNTHETIC data only (uses the v1.7 generator's own functions: people, cycle calendar, cycle_symptoms).

Targets (step3e_femstate_sorebreasts.json, 'links'): cramps lag-1 r, sore breasts lag-1 r, same-day r, sore breasts today ->
cramps tomorrow r. Parameters: phi_cramps, phi_sorebreasts (hidden-level persistence), rho (same-day link of the daily changes).
Grid search on 300 natural-cycle women x 180 days (seed 31, as in step 3d); best = smallest sum of squared differences.
Output: reports/results/step3f_calibrate_v1_7.json (read by the v1.7 generator)
Usage: python scripts/step3f_calibrate_v1_7.py
"""
import sys, json, time, itertools, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from bw.synth import generator_v1_7 as G
warnings.filterwarnings("ignore")
RES = ROOT / "reports" / "results"
t0 = time.time()
S = G.load_settings()
sym = json.loads((ROOT / S["cycle_symptoms"]["shares_file"]["value"]).read_text())
L = sym["links"]
TARGET = {"cramps_lag1": L["cramps_lag1_autocorr"]["r_within"], "sorebreasts_lag1": L["sorebreasts_lag1_autocorr"]["r_within"],
          "same_day": L["sorebreasts_cramps_same_day"]["r_within"], "sb_today_cramps_tomorrow": L["sorebreasts_today_cramps_tomorrow"]["r_within"]}

rng = np.random.default_rng(31); rng_dr = np.random.default_rng(32); rng_new = np.random.default_rng(33)
P = G.make_persons(S, 900, 0, rng, rng_dr, False, rng_new)
P = P[P.cycle_status == "natural"].head(300)
G.LUTEAL_CURVE = S["cycle"]["rhr_luteal_curve"]["value"]
WINS = [G.cycle_calendar(p, rng, 180, S)[3] for _, p in P.iterrows()]


def within_r(xs, ys):
    a, b = [], []
    for x, y in zip(xs, ys):
        ok = ~np.isnan(x) & ~np.isnan(y)
        if ok.sum() >= 20 and x[ok].std() > 0 and y[ok].std() > 0:
            a.append(x[ok] - x[ok].mean()); b.append(y[ok] - y[ok].mean())
    return float(np.corrcoef(np.concatenate(a), np.concatenate(b))[0, 1])


def stats(calib, seed=5):
    r = np.random.default_rng(seed); s = dict(sym, calib=calib)
    C, B = zip(*[G.cycle_symptoms(r, 180, w, s) for w in WINS])
    lag = lambda X: [x[:-1] for x in X]; lead = lambda X: [x[1:] for x in X]
    return {"cramps_lag1": within_r(lag(C), lead(C)), "sorebreasts_lag1": within_r(lag(B), lead(B)),
            "same_day": within_r(B, C), "sb_today_cramps_tomorrow": within_r(lag(B), lead(C))}


rows = []
for pc, pb, rho in itertools.product([0.80, 0.85, 0.90, 0.93, 0.95, 0.97], [0.93, 0.95, 0.97, 0.98, 0.99, 0.995], [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]):
    st = stats({"phi_cramps": pc, "phi_sorebreasts": pb, "rho": rho})
    loss = sum((st[k] - TARGET[k]) ** 2 for k in TARGET)
    rows.append({"phi_cramps": pc, "phi_sorebreasts": pb, "rho": rho, **{k: round(v, 3) for k, v in st.items()}, "loss": round(loss, 5)})
T = pd.DataFrame(rows).sort_values("loss")
best = T.iloc[0]
out = {"label": "SYNTHETIC calibration", "targets_femstate": TARGET, "women": int(len(P)), "days": 180, "seed": 31,
       "best": {"phi_cramps": float(best.phi_cramps), "phi_sorebreasts": float(best.phi_sorebreasts), "rho": float(best.rho)},
       "best_achieved": {k: float(best[k]) for k in TARGET}, "top5": T.head(5).to_dict("records"), "seconds": round(time.time() - t0, 1)}
(RES / "step3f_calibrate_v1_7.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ["targets_femstate", "best", "best_achieved", "seconds"]}, indent=1))
