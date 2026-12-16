"""Step 3d: calibrate the hidden restless and overload shifts so the generated 1-5 answers reproduce the published effect sizes
(Ali, 9 Dec 2026). The papers measured their gaps on questionnaire answers, so the answers are the right target; turning a
continuous effect into 5 answer steps shrinks it by about 15-25% (step3c_realism_checks), which this undoes.
Targets (day-level SMD, women, full check-in format, fixed settings):
  restless  combined +1.65 and inattentive-only +0.12 vs no ADHD (gap / no-ADHD SD), together ADHD 0.96 (Adler 2019, our d = gap / no-ADHD SD, measured the same way here) - also reported: combined vs inattentive 1.53, men vs women without ADHD 0.47
  overload  ADHD vs no ADHD 1.17 (Jurek 2025)
Method: separate factors for combined, inattentive-only and men (each shift aimed at its own target; combined +1.65 and
inattentive +0.12 vs no ADHD are the shifts implied by Adler 0.96 and Corominas-Roso 1.53 with 45% inattentive) and one for overload;
run 1 with factors 1.0, then factor *= target / measured for 2 more runs, run 4 = check.
Each run: 900 women + 450 men x 180 days, seed 31 (not the v1.6 seed). Writes the final factors into settings_v1_6.yaml.
Output: reports/results/step3d_calibrate_v1_6.json
Run   : python scripts/step3d_calibrate_v1_6.py
"""
import json, re, sys, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np
from bw.synth import generator_v1_6 as G

warnings.filterwarnings("ignore")
YAML = ROOT / "bw" / "synth" / "settings_v1_6.yaml"


def smd(a, b):
    a, b = a.dropna(), b.dropna()
    sp = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / sp)


def glass(a, b):
    """(mean a - mean b) / SD of b: the definition of our Adler d (no-ADHD SD as denominator, step3a_paper_arithmetic.py)"""
    a, b = a.dropna(), b.dropna()
    return float((a.mean() - b.mean()) / b.std())


def measure(k, ko):
    S = G.load_settings(overrides=[f"new_items.restless_rating_calib={json.dumps(k)}", f"new_items.overload_rating_calib={ko}"])
    P, D, R = G.generate(S, n_women=900, n_men=450, days=180, seed=31)
    D = D.drop(columns=["sex"]).merge(P[["person_id", "sex", "adhd", "presentation", "checkin_format"]], on="person_id")
    f = D[D.checkin_format == "full"]; w = f[f.sex == "female"]; m = f[f.sex == "male"]
    no = w[w.adhd == 0].restless_impulsive
    return {"restless_combined": glass(w[w.presentation == "combined"].restless_impulsive, no),
            "restless_inattentive": glass(w[w.presentation == "inattentive"].restless_impulsive, no),
            "restless_men_no_adhd": smd(m[m.adhd == 0].restless_impulsive, no),
            "restless_adhd": glass(w[w.adhd == 1].restless_impulsive, no),
            "restless_combined_vs_inattentive": smd(w[w.presentation == "combined"].restless_impulsive, w[w.presentation == "inattentive"].restless_impulsive),
            "overload_adhd": smd(w[w.adhd == 1].sensory_overload, w[w.adhd == 0].sensory_overload)}


T = {"restless_combined": 1.65, "restless_inattentive": 0.12, "restless_men_no_adhd": 0.47, "overload_adhd": 1.17}
KEY = {"restless_combined": "combined", "restless_inattentive": "inattentive", "restless_men_no_adhd": "men_no_adhd"}
log = []; k = {"combined": 1.0, "inattentive": 1.0, "men_no_adhd": 1.0}; ko = 1.0
for step in range(4):
    r = {a: round(v, 3) for a, v in measure(k, ko).items()}
    log.append({"run": step + 1, "restless_calib": {a: round(v, 3) for a, v in k.items()}, "overload_calib": round(ko, 3), **r}); print(log[-1], flush=True)
    if step < 3:
        for t_, kk in KEY.items():
            k[kk] *= T[t_] / r[t_]
        ko *= T["overload_adhd"] / r["overload_adhd"]
final = {"restless_rating_calib": log[-1]["restless_calib"], "overload_rating_calib": log[-1]["overload_calib"]}
s = YAML.read_text(encoding="utf-8")
kr = final["restless_rating_calib"]
s, n = re.subn(r"(  restless_rating_calib: \{value: )\{[^}]*\}", r"\g<1>{combined: %s, inattentive: %s, men_no_adhd: %s}" % (kr["combined"], kr["inattentive"], kr["men_no_adhd"]), s); assert n == 1
s, n = re.subn(r"(  overload_rating_calib: \{value: )[0-9.]+", r"\g<1>%s" % final["overload_rating_calib"], s); assert n == 1
YAML.write_text(s, encoding="utf-8")
out = {"targets": {**T, "check_restless_adhd_average": 0.96, "check_restless_combined_vs_inattentive": 1.53}, "runs": log, "final": final}
(ROOT / "reports" / "results" / "step3d_calibrate_v1_6.json").write_text(json.dumps(out, indent=1))
print("final", final)
