"""Phase 6: ADHD and confounder checks (person-level).
Features from minute activity: nonparametric rest-activity measures (IS, IV, M10, L5, RA; Van Someren et al. 1999,
Goncalves et al. 2015) plus mean / variability / night activity; heart rate and RMSSD from RR intervals.
Basis: adults with ADHD move more on actigraphy (De Crescenzo et al. 2016) and show more variable sleep
(Denyer et al. 2025). Comparisons: HYPERAKTIV ADHD vs clinical controls; Depresjon depression vs controls.
Mann-Whitney U with Benjamini-Hochberg correction; effect size = rank-biserial r. Only aggregates written.
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
from bw.config import RES
from bw.loaders import load_hyperaktiv, load_depresjon


def activity_features(s: pd.Series) -> dict:
    s = s.sort_index()
    s = s[~s.index.duplicated()]
    h = s.resample("h").mean().dropna()
    if len(h) < 48:
        return {}
    prof = h.groupby(h.index.hour).mean()
    n, mean = len(h), h.mean()
    IS = (n * ((prof - mean) ** 2).sum()) / (24 * ((h - mean) ** 2).sum())
    IV = (n * (np.diff(h.values) ** 2).sum()) / ((n - 1) * ((h - mean) ** 2).sum())
    roll = pd.concat([prof, prof]).rolling(10).mean().iloc[9:33]
    M10 = roll.max(); L5 = pd.concat([prof, prof]).rolling(5).mean().iloc[4:28].min()
    night = s[(s.index.hour >= 0) & (s.index.hour < 6)]
    day = s.resample("D").mean()
    return {"mean_activity": s.mean(), "sd_activity": s.std(), "share_zero_minutes": (s == 0).mean(),
            "night_activity_00_06": night.mean(), "day_to_day_cv": day.std() / day.mean() if day.mean() else np.nan,
            "IS": IS, "IV": IV, "M10": M10, "L5": L5, "RA": (M10 - L5) / (M10 + L5) if (M10 + L5) else np.nan,
            "days": len(day)}


def rr_features(rr: np.ndarray) -> dict:
    rr = rr[(rr > 300) & (rr < 2000)]
    if len(rr) < 500:
        return {}
    d = np.diff(rr); ok = np.abs(d) < 0.2 * rr[:-1]
    return {"mean_hr": 60000 / rr.mean(), "rmssd": float(np.sqrt(np.mean(d[ok] ** 2)))}


def bh(p):
    p = np.asarray(p); o = np.argsort(p); r = np.empty_like(p)
    adj = p[o] * len(p) / (np.arange(len(p)) + 1)
    r[o] = np.minimum.accumulate(adj[::-1])[::-1]
    return np.minimum(r, 1)


def compare(df, group_col, a_label, b_label, feats, name):
    out = []
    for f in feats:
        a = df.loc[df[group_col] == 1, f].dropna(); b = df.loc[df[group_col] == 0, f].dropna()
        if len(a) < 5 or len(b) < 5:
            continue
        u = mannwhitneyu(a, b, alternative="two-sided")
        out.append({"comparison": name, "feature": f, f"n_{a_label}": len(a), f"n_{b_label}": len(b),
                    f"median_{a_label}": round(float(a.median()), 3), f"median_{b_label}": round(float(b.median()), 3),
                    "rank_biserial_r": round(float(2 * u.statistic / (len(a) * len(b)) - 1), 3), "p": float(u.pvalue)})
    out = pd.DataFrame(out)
    if len(out):
        out["p_bh"] = bh(out["p"].values).round(4); out["p"] = out["p"].round(4)
    return out


info, act, rr = load_hyperaktiv()
rows = []
for _, r in info.iterrows():
    pid = int(r["ID"]); feat = {"ID": pid}
    if pid in act: feat.update(activity_features(act[pid]))
    if pid in rr: feat.update(rr_features(rr[pid]))
    rows.append(feat)
hy = info.merge(pd.DataFrame(rows), on="ID", how="left")
afeats = ["mean_activity", "sd_activity", "share_zero_minutes", "night_activity_00_06", "day_to_day_cv", "IS", "IV", "RA", "M10", "L5"]
res_h = compare(hy, "ADHD", "adhd", "clinical_controls", afeats + ["mean_hr", "rmssd"], "HYPERAKTIV: ADHD vs clinical controls")
stim = hy[hy.ADHD == 1].copy()
stim["on_stim"] = (pd.to_numeric(stim["MED_Stimulants"], errors="coerce") > 0).astype(int)
res_s = compare(stim, "on_stim", "stimulants", "no_stimulants", afeats + ["mean_hr", "rmssd"], "HYPERAKTIV ADHD: stimulants vs none")

scores, dact = load_depresjon()
rows = []
for pid, s in dact.items():
    f = activity_features(s); f["number"] = pid; f["depressed"] = int(pid.startswith("condition")); rows.append(f)
de = pd.DataFrame(rows)
res_d = compare(de, "depressed", "depression", "controls", afeats, "Depresjon: depression vs controls")

res = pd.concat([res_h, res_s, res_d], ignore_index=True)
res.to_csv(RES / "phase6_adhd_confounders.csv", index=False)
pd.set_option("display.width", 200)
print(res[["comparison", "feature", "rank_biserial_r", "p", "p_bh"]].to_string())
summary = {"hyperaktiv_persons_with_activity": int(hy["mean_activity"].notna().sum()),
           "hyperaktiv_persons_with_rr": int(hy["mean_hr"].notna().sum()),
           "adhd_on_stimulants": int(stim["on_stim"].sum()), "depresjon_persons": len(de)}
json.dump(summary, open(RES / "phase6_summary.json", "w"), indent=1)
print(summary)
