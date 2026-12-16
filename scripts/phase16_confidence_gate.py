"""Phase 16: the confidence gate ("the app speaks only when confident") tested on the phase-14 walk-forward predictions.

For each dataset (rolling labels) and model (check-in only C, watch + check-in WC, watch only W, persistence), the app
warns only on the days with the highest predicted risk. Coverage = share of days it speaks. Reported per coverage:
precision (share of warned days that really were harder days), lift over the base rate, recall (share of all harder
days that got a warning), warnings per person per week. Two gates: GLOBAL (one risk cut-off for everyone, set on the
pooled test days - optimistic) and PERSONAL (each person's own top x% of days - what an app would do after learning
her). Uncertainty: 95% bootstrap interval over people for precision at 10% coverage.
Usage: python scripts/phase16_confidence_gate.py   (needs phase14 run first; reads data/interim/phase14_preds_*.parquet)
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from bw.config import DATA_OUT, RES, RANDOM_SEED

COV = [0.05, 0.10, 0.20, 0.50, 1.00]


def gate(df, col, cov, personal):
    if personal:
        r = df.groupby("person_id")[col].rank(pct=True, method="first")
        return r > 1 - cov
    return df[col] >= df[col].quantile(1 - cov) if cov < 1 else pd.Series(True, index=df.index)


def boot_prec(df, col, cov, personal, n=1000):
    rng = np.random.default_rng(RANDOM_SEED); ids = df.person_id.unique(); out = []
    g = {k: v for k, v in df.groupby("person_id")}
    for _ in range(n):
        s = pd.concat([g[i] for i in rng.choice(ids, len(ids))], ignore_index=True)
        w = gate(s, col, cov, personal)
        if w.sum():
            out.append(s.y[w].mean())
    return [round(float(np.percentile(out, 2.5)), 3), round(float(np.percentile(out, 97.5)), 3)]


rows = []
for f in sorted(DATA_OUT.glob("phase14_preds_*_hard_roll.parquet")):
    ds = f.stem.replace("phase14_preds_", "").replace("_hard_roll", "")
    df = pd.read_parquet(f).dropna(subset=["y"]).reset_index(drop=True)
    base = df.y.mean(); weeks = df.groupby("person_id").size().sum() / 7
    for col, name in [("p_C", "check-in only"), ("p_WC", "watch + check-in"), ("p_W", "watch only"), ("p_persistence", "persistence")]:
        for personal in (False, True):
            for cov in COV:
                w = gate(df, col, cov, personal)
                if not w.sum():
                    continue
                prec = df.y[w].mean()
                r = {"dataset": ds, "model": name, "gate": "personal" if personal else "global", "coverage": cov,
                     "people": int(df.person_id.nunique()), "base_rate": round(float(base), 3),
                     "precision": round(float(prec), 3), "lift": round(float(prec / base), 2),
                     "recall": round(float(df.y[w].sum() / df.y.sum()), 3),
                     "warnings_per_person_week": round(float(w.sum() / weeks), 2)}
                if cov == 0.10 and col in ("p_C", "p_WC"):
                    r["precision_ci95"] = boot_prec(df, col, cov, personal)
                rows.append(r)
R = pd.DataFrame(rows)
R.to_csv(RES / "phase16_confidence_gate.csv", index=False)
pd.set_option("display.width", 250)
print(R[R.coverage.isin([0.05, 0.10, 0.20, 1.0]) & R.model.isin(["check-in only", "watch + check-in", "watch only"])]
      .to_string(index=False))
