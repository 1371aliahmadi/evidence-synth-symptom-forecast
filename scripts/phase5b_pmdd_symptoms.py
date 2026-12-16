"""v1.2 Phase 5b: how much more likely is a hard day around menstruation? (real data instead of a guess)
Data: cpass PMDD_data (github.com/lasy/cpass, CC BY 4.0; source Dr. Tory Eisenlohr-Moul): daily DRSP ratings
(1-6) for 24 DSM-5 items, 20 people, ~2 cycles each. Cycles run ovulation to ovulation: 'pre' days count back
from menses onset (-1 = day before), 'post' days count forward (1 = first day of menses).
ADHD-adjacent items: 10 difficulty concentrating, 11 lethargy, 16 overwhelmed, 17 out of control.
Hard day = same rule as the forecaster (worst 20% of the person's days and worse than their usual day).
Perimenstrual window = 3 days before to 3 days after menses onset (as in the Phase 8 simulation).
Caveat: this is a PMDD-assessment sample, so cycle effects are likely stronger than in the general population.
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bw.config import DATASETS, RES, FIG, RANDOM_SEED, HARD_DAY_QUANTILE

rng = np.random.default_rng(RANDOM_SEED)
d = pd.read_csv(DATASETS / "cpass_PMDD" / "PMDD_data.csv")
ITEMS = {10: "difficulty concentrating", 11: "lethargy", 16: "overwhelmed", 17: "out of control"}
d = d[d["item"].isin(ITEMS)]
day = d.groupby(["subject", "cycle", "phase", "day"])["drsp_score"].mean().rename("score").reset_index()
day["cday"] = np.where(day["phase"] == "pre", day["day"], day["day"])   # pre: -n..-1, post: 1..n
day["z"] = day.groupby("subject")["score"].transform(lambda s: (s - s.mean()) / (s.std(ddof=0) or 1))
q = day.groupby("subject")["score"].transform(lambda s: s.quantile(HARD_DAY_QUANTILE))
med = day.groupby("subject")["score"].transform("median")
day["hard"] = ((day["score"] >= q) & (day["score"] > med)).astype(int)
day["peri"] = day["cday"].between(-3, 3)


def rr(df):
    a, b = df.loc[df.peri, "hard"].mean(), df.loc[~df.peri, "hard"].mean()
    return a / b if b > 0 else np.nan


subs = day["subject"].unique()
boot = [rr(pd.concat([day[day.subject == s] for s in rng.choice(subs, len(subs))])) for _ in range(500)]
per_subject = day.groupby("subject").apply(rr).replace([np.inf], np.nan).dropna()
res = {"subjects": int(len(subs)), "person_days": int(len(day)),
       "hard_rate_perimenstrual": round(float(day.loc[day.peri, "hard"].mean()), 3),
       "hard_rate_other_days": round(float(day.loc[~day.peri, "hard"].mean()), 3),
       "risk_ratio": round(float(rr(day)), 2),
       "risk_ratio_ci95": [round(float(np.nanpercentile(boot, 2.5)), 2), round(float(np.nanpercentile(boot, 97.5)), 2)],
       "risk_ratio_median_per_person": round(float(per_subject.median()), 2),
       "items": ITEMS}
json.dump(res, open(RES / "phase5b_pmdd_risk_ratio.json", "w"), indent=1)
print(json.dumps(res, indent=1))

curve = day[day.cday.between(-14, 14)].groupby("cday")["z"].agg(["mean", "count"])
fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.axvspan(-3, 3, color="#c23a6b", alpha=0.12, lw=0); ax.axvline(0.5, color="grey", lw=0.8, ls=":")
ax.plot(curve.index, curve["mean"], marker="o", ms=3, color="#7a3fc2")
ax.set_xlabel("cycle day (negative = days before period, 1 = first day of period)")
ax.set_ylabel("ADHD-adjacent symptoms\n(within-person z)")
ax.set_title(f"PMDD daily ratings: concentration, overwhelm, lethargy (n={res['subjects']})")
fig.tight_layout(); fig.savefig(FIG / "phase5b_pmdd_symptom_curve.png", dpi=150)
