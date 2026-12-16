"""Reproducibility pass: the hand calibrations in the frozen v1.5 settings (3 Dec 2026, chat turns 450-473), redone as a log.
For each calibrated setting the frozen generator (bw/synth/generator.py, unchanged) is run with the old value and the
final value on 300 synthetic women x 180 days (seed 11), and the statistic it was tuned to is measured.
  checkin_layer.restart_factor  0.35 -> 0.5  : overall check-in rate, real 0.59-0.75 (phase 22 note: 0.35 gave 0.53)
  links.state_ar_phi            0.35 -> 0.15 : day-to-day r of the overall rating, real 0.11-0.24 (note: 0.35 gave 0.39)
  checkin_layer.item_noise_sd   0.55 -> 0.95 : within-person r between items, real |r| 0.31-0.37 (note: 0.55 gave 0.59)
  intense_workout active 26.0   arithmetic   : real +73 active min on workout days minus 6,400 steps x 7.35 min per 1,000 steps
Output: reports/results/repro_v1_5_calibrations.json
Run   : python scripts/repro_v1_5_calibrations.py
"""
import json, sys, warnings, itertools
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from bw.synth import generator as G

warnings.filterwarnings("ignore")
ITEMS = ["mood", "calm", "energy", "focus", "task_start"]


def stats(D):
    D = D.copy(); D["badness"] = -D[ITEMS].mean(axis=1)
    lag1, inter = [], []
    for pid, g in D.groupby("person_id"):
        b = g.badness
        if b.notna().sum() >= 20:
            lag1.append(b.autocorr(1))
        x = g[ITEMS].dropna()
        if len(x) >= 20:
            c = x.corr().values[np.triu_indices(len(ITEMS), 1)]
            inter.append(np.nanmedian(np.abs(c)))
    return {"checkin_rate": round(float(D.checked_in.mean()), 3), "rating_lag1_median": round(float(np.nanmedian(lag1)), 3),
            "inter_item_abs_r_median": round(float(np.nanmedian(inter)), 3)}


res = {}
for name, sets in [("final v1.5", []), ("restart_factor 0.35", ["checkin_layer.restart_factor=0.35"]),
                   ("state_ar_phi 0.35", ["links.state_ar_phi=0.35"]), ("item_noise_sd 0.55", ["checkin_layer.item_noise_sd=0.55"])]:
    S = G.load_settings(overrides=sets)
    P, D, R = G.generate(S, 300, 180, 11)
    res[name] = stats(D); print(name, res[name], flush=True)
S = G.load_settings()
res["active_26_arithmetic"] = {"real_extra_active_min": 73, "steps_extra": S["events"]["intense_workout"]["steps"],
                               "active_per_1000_steps": S["activity"]["active_per_1000_steps"]["value"],
                               "explained_by_steps": round(S["events"]["intense_workout"]["steps"] / 1000 * S["activity"]["active_per_1000_steps"]["value"], 1),
                               "remaining": round(73 - S["events"]["intense_workout"]["steps"] / 1000 * S["activity"]["active_per_1000_steps"]["value"], 1),
                               "setting": S["events"]["intense_workout"]["active"]}
(ROOT / "reports" / "results" / "repro_v1_5_calibrations.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res["active_26_arithmetic"]))
