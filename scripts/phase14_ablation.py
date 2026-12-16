"""Phase 14: where does the forecast come from, how sure are we, and do separate targets or personal models help?

Answers the review points (28 Nov 2026), all with the walk-forward test of phase 4d (cuts at 40/55/70/85/100% of each
person's own timeline) and the SAME test rows for every model of a target:
1. Ablation, target = harder day tomorrow:
     W   watch only (watch z-scores, 3/7-day means, sleep regularity, her running watch averages, missing-watch flags,
         day of week) = an early warning without any check-in
     C   check-in only (today's check-in z-score, today hard yes/no, her running badness average, days since last
         check-in, day of week) = an evening forecast from her rating alone
     WC  watch + check-in (the phase 4d model)
     fem-state also: W+cyc and WC+cyc (calendar cycle position + personal cycle map)
     persistence (tomorrow like today) and SH (WC with each person's own coefficients shrunk toward the group
     model, k = 30 pseudo-days; the v1.3 'hierarchical' model) on the same rows.
2. Uncertainty: per-person AUROC (>= 10 test days with both classes), median over people with a 95% bootstrap interval
   over PEOPLE (2,000 resamples); each model vs WC person by person (median difference, bootstrap interval, Wilcoxon).
3. Separate targets: PMData mood, stress, fatigue, readiness; LifeSnaps tired, sad, tense/anxious flags;
   fem-state mood swings, stress, fatigue. Each with the WC inputs + today's value of that item.
4. SH (shrinkage) is part of 1.
Labels: rolling (her previous 28 rated days, as in phase 4d) and fixed (cut-offs from her first 40% of rated days).
fem-state: fresh entries only (symptom rows identical to the day before dropped), stretches kept apart.
Usage: python scripts/phase14_ablation.py <pmdata|lifesnaps|openmhc_hourly|femstate|summary>
Only aggregates are written (reports/results/phase14_*.csv).
"""
import sys, warnings
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from bw.config import RES, RANDOM_SEED, DATA_OUT

warnings.filterwarnings("ignore")
CUTS = [0.40, 0.55, 0.70, 0.85, 1.0001]
WIN, MINP, K_SHRINK, NBOOT = 28, 10, 30, 2000


def roll_label(lab, worse_is_high=True):
    """lab: a person's rated values (index = rows, NaN dropped). Returns hard (0/1) and z vs previous 28 rated days."""
    x = lab if worse_is_high else -lab
    thr = x.shift(1).rolling(WIN, min_periods=MINP).quantile(0.8); med = x.shift(1).rolling(WIN, min_periods=MINP).median()
    mu = x.shift(1).rolling(WIN, min_periods=MINP).mean(); sd = x.shift(1).rolling(WIN, min_periods=MINP).std().replace(0, np.nan)
    hard = ((x >= thr) & (x > med)).astype(float).where(thr.notna())
    return hard, ((x - mu) / sd).clip(-5, 5)


def fix_label(lab, worse_is_high=True):
    x = lab if worse_is_high else -lab
    early = x.iloc[: max(int(len(x) * CUTS[0]), MINP)]
    return ((x >= early.quantile(0.8)) & (x > early.median())).astype(float)


def add_item_targets(d, key, items, binary=False):
    """For each item: today's hard (or flag) + z, and tomorrow's target, per person (rolling labels)."""
    out = []
    for _, p in d.groupby(key, sort=False):
        p = p.copy()
        for it, worse_high in items:
            lab = p[it].dropna()
            if binary:
                p[f"{it}_hard"] = p[it]; p[f"{it}_z"] = p[it]
            elif len(lab) >= 20:
                h, z = roll_label(lab, worse_high)
                p[f"{it}_hard"] = h.reindex(p.index); p[f"{it}_z"] = z.reindex(p.index)
            else:
                p[f"{it}_hard"] = np.nan; p[f"{it}_z"] = np.nan
            p[f"next_{it}"] = p[f"{it}_hard"].shift(-1)
        out.append(p)
    return pd.concat(out)


# ------------------------------------------------------------------------------------------- walk-forward engine
def walk(u, key, ycol, variants, persist_col=None, shrink_variant=None):
    u = u.copy()
    u["pos"] = u.groupby(key).cumcount() / u.groupby(key)[ycol].transform("count")
    allf = sorted({f for fs in variants.values() for f in fs})
    out = []
    for k in range(len(CUTS) - 1):
        tr = u[u.pos < CUTS[k]]; te = u[(u.pos >= CUTS[k]) & (u.pos < CUTS[k + 1])].copy()
        if len(te) == 0 or tr[ycol].nunique() < 2:
            continue
        gm = tr[ycol].mean(); st = tr.groupby(key)[ycol].agg(["sum", "count"])
        te["p_ref"] = te[key].map((st["sum"] + 20 * gm) / (st["count"] + 20)).fillna(gm).values
        if persist_col:
            rates = tr.groupby(tr[persist_col].fillna(-1))[ycol].mean()
            te["p_persistence"] = te[persist_col].fillna(-1).map(rates).fillna(gm).values
        mu = tr[allf].astype(float).mean(); sd = tr[allf].astype(float).std().replace(0, 1).fillna(1)
        for name, f in variants.items():
            Z = lambda x: ((x[f].astype(float) - mu[f]) / sd[f]).fillna(0.0).values
            m = LogisticRegression(C=0.3, max_iter=3000).fit(Z(tr), tr[ycol])
            te[f"p_{name}"] = m.predict_proba(Z(te))[:, 1]
            if name == shrink_variant:
                bg = np.r_[m.intercept_, m.coef_[0]]; Zt = Z(te); pr = np.zeros(len(te))
                per = {}
                for pid, v in tr.groupby(key):
                    if v[ycol].nunique() == 2 and len(v) >= 10:
                        mi = LogisticRegression(C=0.3, max_iter=3000).fit(Z(v), v[ycol]); per[pid] = (np.r_[mi.intercept_, mi.coef_[0]], len(v))
                for i, pid in enumerate(te[key].values):
                    b = bg
                    if pid in per:
                        bi, n = per[pid]; w = n / (n + K_SHRINK); b = w * bi + (1 - w) * bg
                    pr[i] = 1 / (1 + np.exp(-(b[0] + Zt[i] @ b[1:])))
                te["p_SH"] = pr
        out.append(te)
    return pd.concat(out) if out else None


def boot_median(x, seed=RANDOM_SEED):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 5:
        return [np.nan, np.nan]
    rng = np.random.default_rng(seed)
    m = np.median(rng.choice(x, (NBOOT, len(x))), axis=1)
    return [round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)]


def score(te, ycol, who, models, ref="WC"):
    pp = {}
    for m in models:
        pp[m] = te.groupby(who).apply(lambda v: roc_auc_score(v[ycol], v[f"p_{m}"]) if v[ycol].nunique() == 2 and len(v) >= 10 else np.nan)
    rows = []
    for m in models:
        a = pp[m].dropna()
        bm = te.groupby(who).apply(lambda v: ((v[f"p_{m}"] - v[ycol]) ** 2).sum()); br = te.groupby(who).apply(lambda v: ((v.p_ref - v[ycol]) ** 2).sum())
        r = {"model": m, "people": int(len(a)), "test_days": int(len(te)), "base_rate": round(float(te[ycol].mean()), 3),
             "pp_auroc_median": round(float(a.median()), 3) if len(a) else np.nan, "ci95": boot_median(a),
             "p_vs_0.5": round(float(wilcoxon(a - 0.5).pvalue), 4) if len(a) >= 6 else np.nan,
             "brier_skill_vs_own_rate": round(float(1 - bm.sum() / br.sum()), 4)}
        if ref in pp and m != ref:
            dif = (pp[m] - pp[ref]).dropna()
            r.update({"diff_vs_" + ref: round(float(dif.median()), 3), "diff_ci95": boot_median(dif),
                      "p_vs_" + ref: round(float(wilcoxon(dif).pvalue), 4) if len(dif) >= 6 and np.any(dif != 0) else np.nan})
        rows.append(r)
    return rows


# ------------------------------------------------------------------------------------------------ datasets
def run_phase4_dataset(name):
    from phase4d_v14 import prepare
    d, wfeat, betw, miss = prepare(name)
    W = wfeat + [b for b in betw if b != "badness_pmean"] + [m for m in miss if m != "days_since_checkin"] + ["dow"]
    C = ["checkin_z", "hard_today", "badness_pmean", "days_since_checkin", "dow"]
    rows = []
    for lab in ["hard_roll", "hard_fix"]:
        d["hard_today"] = d[lab]
        V = {"W": W, "C": C, "WC": sorted(set(W + C))}
        u = d[d[f"next_{lab}"].notna()]
        te = walk(u, "person_id", f"next_{lab}", V, persist_col="hard_today", shrink_variant="WC")
        te[["person_id", f"next_{lab}", "p_ref", "p_persistence", "p_W", "p_C", "p_WC"]].rename(columns={f"next_{lab}": "y"}) \
            .to_parquet(DATA_OUT / f"phase14_preds_{name}_{lab}.parquet", index=False)   # per-day predictions (never share)
        for r in score(te, f"next_{lab}", "person_id", ["persistence", "W", "C", "WC", "SH"]):
            rows.append({"dataset": name, "labels": lab.split("_")[1], "target": "harder day tomorrow", **r})
    # separate targets (rolling labels)
    if name == "pmdata":
        items, binary = [("lab_mood", False), ("lab_stress", False), ("lab_fatigue", False), ("lab_readiness", False)], False
    elif name == "lifesnaps":
        items, binary = [("lab_tired", True), ("lab_sad", True), ("lab_tense_anxious", True)], True
        for it, _ in items:                      # flag not ticked on an answered day = 0
            d[it] = pd.to_numeric(d[it], errors="coerce").fillna(0).clip(0, 1).where(d["badness"].notna())
    else:
        items = []
    if items:
        d["hard_today"] = d["hard_roll"]
        di = add_item_targets(d, "person_id", items, binary)
        base = sorted(set(W + C))
        for it, _ in items:
            y = f"next_{it}"
            u = di[di[y].notna()]
            V = {"WC": base, "WC+item": base + [f"{it}_z", f"{it}_hard"]}
            te = walk(u, "person_id", y, V, persist_col=f"{it}_hard")
            if te is None:
                continue
            for r in score(te, y, "person_id", ["persistence", "WC", "WC+item"]):
                rows.append({"dataset": name, "labels": "flag" if binary else "roll", "target": it.replace("lab_", "") + " tomorrow", **r})
    return rows


def run_femstate():
    import phase13_femstate as p13
    p13.FRESH = True
    d, L = p13.load(); d = p13.realtime(d, L)
    parts = []
    for _, p in d.groupby("ps"):
        p = p.copy(); lab = p["mood"].dropna()
        if len(lab) < 30:
            continue
        h, z = roll_label(lab); p["hard_roll"] = h.reindex(p.index); p["checkin_z"] = z.reindex(p.index)
        p["hard_fix"] = fix_label(lab).reindex(p.index)
        for c in ["hard_roll", "hard_fix"]:
            p[f"next_{c}"] = p[c].shift(-1)
        parts.append(p)
    d = pd.concat(parts, ignore_index=True)
    # personal cycle map (calendar), as in phase 13
    b1 = np.floor(d["phi_hat"] * 10).clip(0, 9); b0 = np.floor(d["phi_today"] * 10).clip(0, 9)
    mp = np.full(len(d), np.nan)
    for pid, idx in d.groupby("pid").indices.items():
        sums = np.zeros(10); cnt = np.zeros(10)
        cz = d["checkin_z"].values[idx]; nb = b1.values[idx]; tb = b0.values[idx]
        for j in range(len(idx)):
            if not np.isnan(nb[j]):
                mp[idx[j]] = sums[int(nb[j])] / (cnt[int(nb[j])] + 8.0)
            if not np.isnan(cz[j]) and not np.isnan(tb[j]):
                sums[int(tb[j])] += cz[j]; cnt[int(tb[j])] += 1
    d["map_hat"] = mp
    g = d.groupby("ps")
    d["mood_pmean"] = g["mood"].transform(lambda s: s.shift(1).expanding(min_periods=5).mean())
    last = d["t"].where(d["mood"].notna())
    d["days_since_checkin"] = (d["t"] - last.groupby(d["ps"]).transform(lambda s: s.shift(1).ffill())).clip(0, 30)
    for c in ["rhr", "hrv", "sleep_min", "steps"]:
        d[f"{c}_pmean"] = g[c].transform(lambda s: s.shift(1).expanding(min_periods=5).mean())
        d[f"miss_{c}"] = d[c].isna().astype(float)
    W = [f"{c}_z" for c in p13.WATCH] + [f"{c}_z_m{w}" for c in p13.WATCH for w in (3, 7)] + \
        [f"{c}_pmean" for c in ["rhr", "hrv", "sleep_min", "steps"]] + [f"miss_{c}" for c in ["rhr", "hrv", "sleep_min", "steps"]] + ["is_weekend"]
    C = ["checkin_z", "hard_today", "mood_pmean", "days_since_checkin", "is_weekend"]
    CYC = ["s1_hat", "c1_hat", "s2_hat", "c2_hat", "peri_hat", "lut_hat", "has_cal", "map_hat"]
    rows = []
    for lab in ["hard_roll", "hard_fix"]:
        d["hard_today"] = d[lab]
        V = {"W": W, "C": C, "WC": sorted(set(W + C)), "W+cyc": W + CYC, "WC+cyc": sorted(set(W + C)) + CYC}
        u = d[d[f"next_{lab}"].notna()]
        te = walk(u, "ps", f"next_{lab}", V, persist_col="hard_today", shrink_variant="WC")
        te[["pid", f"next_{lab}", "p_ref", "p_persistence", "p_W", "p_C", "p_WC"]].rename(columns={"pid": "person_id", f"next_{lab}": "y"}) \
            .to_parquet(DATA_OUT / f"phase14_preds_femstate_{lab}.parquet", index=False)
        for r in score(te, f"next_{lab}", "pid", ["persistence", "W", "C", "WC", "SH", "W+cyc", "WC+cyc"]):
            rows.append({"dataset": "femstate", "labels": lab.split("_")[1], "target": "harder day tomorrow", **r})
    d["hard_today"] = d["hard_roll"]
    di = add_item_targets(d, "ps", [("moodswing", True), ("stress", True), ("fatigue", True)])
    base = sorted(set(W + C))
    for it in ["moodswing", "stress", "fatigue"]:
        y = f"next_{it}"; u = di[di[y].notna()]
        te = walk(u, "ps", y, {"WC": base, "WC+item": base + [f"{it}_z", f"{it}_hard"]}, persist_col=f"{it}_hard")
        for r in score(te, y, "pid", ["persistence", "WC", "WC+item"]):
            rows.append({"dataset": "femstate", "labels": "roll", "target": f"{it} tomorrow", **r})
    return rows


if __name__ == "__main__":
    arg = sys.argv[1]
    pd.set_option("display.width", 320); pd.set_option("display.max_columns", 30)
    if arg == "summary":
        S = pd.concat([pd.read_csv(f) for f in sorted(RES.glob("phase14_ablation_*.csv")) if "summary" not in f.name])
        S.to_csv(RES / "phase14_ablation_summary.csv", index=False)
        print(S.to_string(index=False))
    else:
        rows = run_femstate() if arg == "femstate" else run_phase4_dataset(arg)
        R = pd.DataFrame(rows)
        R.to_csv(RES / f"phase14_ablation_{arg}.csv", index=False)
        print(R.drop(columns=["dataset"]).to_string(index=False))
