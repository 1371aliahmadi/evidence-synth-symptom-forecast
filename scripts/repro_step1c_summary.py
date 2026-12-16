"""Reproducibility pass: the summary numbers of the step 1c correlation map (made with inline commands on 8 Dec, chat turn 730).
Rules: significant = q < 0.05 (BH FDR); robust = q < 0.05 AND the person-bootstrap 95% CI excludes 0.
Input : reports/results/step1c_correlation_map.csv (made by scripts/step1c_correlation_map.py)
Output: reports/results/repro_step1c_summary.json, reports/results/repro_step1c_robust.csv
Run   : python scripts/repro_step1c_summary.py
"""
import json
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; RES = ROOT / "reports" / "results"
m = pd.read_csv(RES / "step1c_correlation_map.csv")
m["significant"] = m.q < 0.05
m["robust"] = m.significant & ((m.ci_low > 0) | (m.ci_high < 0))
rob = m[m.robust].assign(abs_r=lambda x: x.r_within.abs()).sort_values("abs_r", ascending=False)
rob.to_csv(RES / "repro_step1c_robust.csv", index=False)
res = {"tests": len(m), "significant_q05": int(m.significant.sum()), "robust": int(m.robust.sum()),
       "max_abs_r_all": round(float(m.r_within.abs().max()), 3), "max_abs_r_robust": round(float(rob.abs_r.max()), 3),
       "per_dataset": {k: {"tests": len(g), "robust": int(g.robust.sum()), "max_abs_r_robust": round(float(g[g.robust].r_within.abs().max()), 3) if g.robust.any() else None}
                       for k, g in m.groupby("dataset")},
       "top10_robust": rob.head(10)[["dataset", "label", "signal", "lag", "r_within", "ci_low", "ci_high", "q", "n_people"]].round(3).to_dict("records")}
(RES / "repro_step1c_summary.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
