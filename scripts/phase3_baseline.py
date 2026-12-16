"""Phase 3: how many days until a personal baseline is stable? (tests the '2-week onboarding' design choice)
Data: OpenMHC daily Apple Watch resting HR and HRV (SDNN). Only aggregates are written.
Method: for users with >= 120 observations, the reference baseline is the median of observations 31-120;
the estimate after k observations is the mean of the first k. We report the share of users whose
estimate is within 1 / 2 bpm (RHR) or within 10% / 20% (HRV) of the reference.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bw.config import DATA_OUT, RES, FIG

df = pd.read_parquet(DATA_OUT / "daily_openmhc.parquet", columns=["person_id", "date", "rhr", "hrv"])
K = [3, 5, 7, 10, 14, 21, 28, 42, 60]
rows = []
for col, tols, rel in [("rhr", (1, 2), False), ("hrv", (0.10, 0.20), True)]:
    d = df.dropna(subset=[col]).sort_values(["person_id", "date"])
    n = d.groupby("person_id")[col].transform("size")
    d = d[n >= 120]
    users = d["person_id"].nunique()
    res = {k: [] for k in K}
    for pid, g in d.groupby("person_id"):
        v = g[col].values
        ref = np.median(v[30:120])
        for k in K:
            est = v[:k].mean()
            err = abs(est - ref) / ref if rel else abs(est - ref)
            res[k].append(err)
    for k in K:
        e = np.array(res[k])
        rows.append({"signal": col, "users": users, "k_days": k, "median_error": round(float(np.median(e)), 3),
                     f"share_within_{tols[0]}": round(float((e <= tols[0]).mean()), 3),
                     f"share_within_{tols[1]}": round(float((e <= tols[1]).mean()), 3)})
out = pd.DataFrame(rows)
out.to_csv(RES / "phase3_baseline_settling.csv", index=False)
print(out.to_string())

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for i, (col, t, lab) in enumerate([("rhr", "share_within_2", "within 2 bpm"), ("hrv", "share_within_0.2", "within 20%")]):
    s = out[out.signal == col]
    ax[i].plot(s.k_days, s[t] * 100, marker="o", color="#2f4fd1", label=lab)
    t2 = "share_within_1" if col == "rhr" else "share_within_0.1"
    ax[i].plot(s.k_days, s[t2] * 100, marker="o", color="#c4620f", label=lab.replace("2 bpm", "1 bpm").replace("20%", "10%"))
    ax[i].axvline(14, color="grey", ls="--", lw=1); ax[i].text(14.5, 5, "14 days", color="grey", fontsize=8)
    ax[i].set_title(f"{'Resting HR' if col=='rhr' else 'HRV (SDNN)'} baseline, n={int(s.users.iloc[0])} users")
    ax[i].set_xlabel("days of data used for the baseline"); ax[i].set_ylabel("% users close to their later baseline")
    ax[i].set_ylim(0, 100); ax[i].legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "phase3_baseline_settling.png", dpi=150)
