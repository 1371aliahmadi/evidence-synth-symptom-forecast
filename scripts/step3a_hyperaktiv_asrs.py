"""Step 3a: restless/impulsive ADHD level, cross-check from HYPERAKTIV (real data, stays on the laptop; only aggregates are written).
HYPERAKTIV has only the ASRS total (no single items), so this gives the ADHD vs other-patient gap on the total score
and the combined vs inattentive-only gap within ADHD.
Input : ../datasets/hyperaktiv.zip (patient_info.csv)
Output: reports/results/step3a_hyperaktiv_asrs.json
Run   : python scripts/step3a_hyperaktiv_asrs.py
"""
import json, zipfile
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT.parent / "datasets" / "hyperaktiv.zip"
OUT = ROOT / "reports" / "results" / "step3a_hyperaktiv_asrs.json"


def smd(a, b):
    sp = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / sp)


info = pd.read_csv(zipfile.ZipFile(ZIP).open("patient_info.csv"), sep=";")
d = info.dropna(subset=["ASRS"])
a, o = d[d.ADHD == 1].ASRS, d[d.ADHD == 0].ASRS
adhd = d[d.ADHD == 1]
res = {
    "note": "ASRS total only (single items not in the dataset); controls are clinic patients without ADHD",
    "item_columns_available": [c for c in info.columns if "ASRS" in c.upper()],
    "adhd_vs_other": {"n": [int(len(a)), int(len(o))], "mean": [round(a.mean(), 1), round(o.mean(), 1)], "smd": round(smd(a, o), 2)},
    "within_adhd_by_type": {"combined": {"n": int((adhd.ADD == 0).sum()), "mean": round(adhd[adhd.ADD == 0].ASRS.mean(), 1)},
                            "inattentive_only": {"n": int((adhd.ADD == 1).sum()), "mean": round(adhd[adhd.ADD == 1].ASRS.mean(), 1)}},
    "sex_codes_counts": {str(k): int(v) for k, v in info.SEX.value_counts().items()},
}
OUT.write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
