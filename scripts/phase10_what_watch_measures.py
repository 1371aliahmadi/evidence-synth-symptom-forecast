"""Phase 10 (v1.4): what can the watch actually measure well? (beyond 'hard days')

Instead of one combined 'hard day' score, test each self-reported item separately against each wearable signal,
WITHIN persons (does a person feel X on days when her own watch shows Y?), and between persons (large OpenMHC).

1. Within-person links: for every item x signal pair, each person's Spearman correlation over her own days
   (>= 20 paired days); summary = median correlation, share of persons with the same sign, Wilcoxon test vs 0,
   Benjamini-Hochberg correction across all pairs of a dataset. Same-day pairing: sleep is assigned to the wake-up
   date, so 'sleep' = last night.
2. Detection with no training at all: per-person AUROC of ONE signal's deviation from her own previous 28 days
   (rolling z-score, past only) for flagging her worst-20% days of the item (cut-off from her previous 28 rated days).
   No model is fitted, so there is no overfitting and no leakage.
3. Between persons (OpenMHC, persons with >= 30 happiness ratings): average sleep, sleep timing variability,
   steps vs average happiness.
Only aggregates are written.
Usage: python scripts/phase10_what_watch_measures.py <pmdata|lifesnaps|openmhc_hourly|ifh|between|summary>
"""
import sys, json, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.metrics import roc_auc_score
from bw.config import DATA_OUT, RES
from bw.features import complete_days, rolling_z

warnings.filterwarnings("ignore")
SIGNALS = ["sleep_min", "sleep_eff", "sleep_onset_h", "rhr", "hrv", "steps", "active_min", "sedentary_min", "hr_night", "temp_night"]
# items oriented so that HIGHER = WORSE (so a positive correlation with a signal means 'more of the signal, worse')
ITEMS = {"pmdata": {"lab_fatigue": -1, "lab_readiness": -1, "lab_sleep_quality": -1, "lab_mood": -1, "lab_stress": -1},
         "lifesnaps": {"lab_tired": 1, "lab_rested_relaxed": -1, "lab_alert": -1, "lab_happy": -1, "lab_sad": 1,
                       "lab_tense_anxious": 1},
         "openmhc_hourly": {"lab_happiness": -1},
         "ifh": {"lab_na": 1, "lab_pa": -1, "lab_upset": 1, "lab_nervous": 1, "lab_irritable": 1, "lab_attentive": -1,
                 "lab_alert": -1, "lab_determined": -1}}
NICE = {"lab_fatigue": "fatigue (worse)", "lab_readiness": "readiness (lower)", "lab_sleep_quality": "sleep quality (worse)",
        "lab_mood": "mood (worse)", "lab_stress": "stress (worse)", "lab_tired": "tired", "lab_rested_relaxed": "not rested",
        "lab_alert": "not alert", "lab_happy": "not happy", "lab_sad": "sad", "lab_tense_anxious": "tense/anxious",
        "lab_happiness": "unhappy", "lab_na": "negative affect (PANAS)", "lab_pa": "low positive affect (PANAS)",
        "lab_upset": "upset", "lab_nervous": "nervous", "lab_irritable": "irritable", "lab_attentive": "not attentive",
        "lab_determined": "not determined"}


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)


def within(name):
    df = pd.read_parquet(DATA_OUT / f"daily_{name}.parquet")
    items = {k: s for k, s in ITEMS[name].items() if k in df}
    for k, s in items.items():
        df[k] = pd.to_numeric(df[k], errors="coerce") * s
    if name.startswith("openmhc"):
        keep = df.groupby("person_id")["lab_happiness"].count(); df = df[df.person_id.isin(keep[keep >= 20].index)]
    sig = [c for c in SIGNALS if c in df and df[c].notna().sum() > 100]
    df = complete_days(df)
    df = rolling_z(df, sig)
    rows = []
    for it in items:
        # person's own rolling cut-off for 'worst 20%' of this item (previous 28 rated days, past only)
        def flag(s):
            lab = s.dropna(); thr = lab.shift(1).rolling(28, min_periods=10).quantile(0.8)
            med = lab.shift(1).rolling(28, min_periods=10).median()
            return ((lab >= thr) & (lab > med)).astype(float).where(thr.notna()).reindex(s.index)
        df["_bad"] = df.groupby("person_id")[it].transform(flag)
        for sg in sig:
            rs, aucs = [], []
            for _, p in df.groupby("person_id"):
                v = p[[it, sg]].dropna()
                if len(v) >= 20 and v[it].nunique() > 1 and v[sg].nunique() > 1:
                    rs.append(spearmanr(v[it], v[sg]).correlation)
                w = p[["_bad", sg + "_z"]].dropna()
                if len(w) >= 15 and w["_bad"].nunique() == 2:
                    aucs.append(roc_auc_score(w["_bad"], w[sg + "_z"]))
            rs = np.array([r for r in rs if np.isfinite(r)]); aucs = np.array(aucs)
            if len(rs) < 6:
                continue
            med = float(np.median(rs))
            auc = float(np.median(aucs)) if len(aucs) else np.nan
            # AUROC direction follows the correlation sign (a signal can flag bad days by being high OR low)
            auc_dir = auc if med >= 0 else 1 - auc
            rows.append({"dataset": name, "item": NICE.get(it, it), "signal": sg, "persons": int(len(rs)),
                         "median_within_r": round(med, 3), "share_same_sign": round(float(np.mean(np.sign(rs) == np.sign(med))), 3),
                         "p": float(wilcoxon(rs).pvalue), "persons_auroc": int(len(aucs)),
                         "flag_auroc_median": round(auc_dir, 3) if np.isfinite(auc) else None})
    R = pd.DataFrame(rows)
    R["p_bh"] = bh(R["p"].values).round(5); R["p"] = R["p"].round(5)
    R = R.sort_values("median_within_r", key=lambda s: -s.abs())
    R.to_csv(RES / f"phase10_within_{name}.csv", index=False)
    pd.set_option("display.width", 250)
    print(R.head(15).to_string(index=False))


def between():
    df = pd.read_parquet(DATA_OUT / "daily_openmhc_hourly.parquet")
    g = df.groupby("person_id")
    P = pd.DataFrame({"n": g["lab_happiness"].count(), "happiness": g["lab_happiness"].mean(),
                      "sleep_h": g["sleep_min"].mean() / 60, "sleep_days": g["sleep_min"].count(),
                      "onset_sd": g["sleep_onset_h"].std(), "steps": g["steps"].mean(), "rhr": g["rhr"].mean()})
    P = P[(P.n >= 30)]
    rows = []
    for c in ["sleep_h", "onset_sd", "steps", "rhr"]:
        v = P[["happiness", c]].dropna()
        v = v[P.loc[v.index, "sleep_days"] >= 14] if c in ("sleep_h", "onset_sd") else v
        r = spearmanr(v["happiness"], v[c])
        rows.append({"signal (person average)": c, "persons": len(v), "spearman_r_with_avg_happiness": round(r.correlation, 3), "p": round(r.pvalue, 5)})
    R = pd.DataFrame(rows); R.to_csv(RES / "phase10_between_openmhc.csv", index=False); print(R.to_string(index=False))


def rhythm():
    """How stable is a person's sleep rhythm measured by the watch? First 7 / 14 nights vs the next 30 nights
    (OpenMHC hourly, persons with >= 44 nights with sleep); rank correlation across persons (test-retest idea)."""
    d = pd.read_parquet(DATA_OUT / "daily_openmhc_hourly.parquet", columns=["person_id", "date", "sleep_min", "sleep_onset_h"])
    d = d.dropna(subset=["sleep_onset_h", "sleep_min"]).sort_values(["person_id", "date"])
    n = d.groupby("person_id").size(); d = d[d.person_id.isin(n[n >= 44].index)]
    rows = []
    for k in (7, 14):
        A, B = [], []
        for _, p in d.groupby("person_id"):
            a, b = p.iloc[:k], p.iloc[k:k + 30]
            A.append([a.sleep_onset_h.mean(), a.sleep_onset_h.std(), a.sleep_min.mean()])
            B.append([b.sleep_onset_h.mean(), b.sleep_onset_h.std(), b.sleep_min.mean()])
        A, B = np.array(A), np.array(B)
        for j, nm in enumerate(["usual bedtime", "bedtime irregularity (SD)", "usual sleep length"]):
            rows.append({"first_nights": k, "measure": nm, "persons": len(A),
                         "rank_corr_with_next_30_nights": round(spearmanr(A[:, j], B[:, j]).correlation, 3)})
    R = pd.DataFrame(rows); R.to_csv(RES / "phase10_sleep_rhythm_stability.csv", index=False); print(R.to_string(index=False))


if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else "summary"
    if a == "rhythm":
        rhythm()
    elif a == "between":
        between()
    elif a == "summary":
        S = pd.concat([pd.read_csv(RES / f"phase10_within_{n}.csv") for n in ITEMS if (RES / f"phase10_within_{n}.csv").exists()])
        S.to_csv(RES / "phase10_within_summary.csv", index=False)
        print(S[S.p_bh < 0.05].sort_values("median_within_r", key=lambda s: -s.abs()).to_string(index=False))
    else:
        within(a)
