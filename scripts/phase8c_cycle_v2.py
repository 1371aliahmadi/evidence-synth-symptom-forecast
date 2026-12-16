"""Phase 8c (v1.4): cycle simulation v2 - women differ, two symptom peaks, realistic phase estimation.

What changed vs phase8b (after review and literature check):
- Women differ: a share of women has NO cycle effect (non-responders); responders differ in strength.
- Two peaks: perimenstrual peak for everyone who responds + an early-luteal (post-ovulation) peak of random weight,
  following Roberts, Eisenlohr-Moul & Martel 2018 (ADHD symptoms rose early-follicular and early-luteal; effect
  stronger in some women).
- Ovulation is not "day L-14": luteal length varies (10-17 days).
- Realistic phase knowledge: the app knows the days since the last period starts (bleeding log) and estimates the
  cycle length from the woman's previous cycles ("calendar"). On mcPHASES, cycle timing alone classified phase as
  well as or better than wearable physiology (Specht et al. 2026 medRxiv preprint: calendar-only 63% accuracy;
  wearable studies 63-68% for 4 phases, Kilungeja et al. 2025). An "oracle" (true phase) is the upper bound.
- Day-to-day mood carries over (AR(1), phi = 0.3; observed lag-1 autocorrelation in our data 0.11-0.25).
New approaches compared (all logistic regression, walk-forward per person):
  A cycle-blind             today's check-in + resting-HR z-score
  B 2-bin phase (v1.3)      A + 'perimenstrual tomorrow' + 'luteal tomorrow' (calendar estimate)
  C smooth cycle features   A + sin/cos of cycle position (2 harmonics -> allows two peaks)
  D personal cycle map      A + the woman's OWN past average at this cycle position (shrunk toward her normal;
                             learns which women respond and where their peaks are)
  E smooth + personal map   C + D
  C*, E* (oracle phase)     same with the true phase (upper bound)
Metrics: per-person AUROC (responders / non-responders), Brier skill vs own rate, false alarms per week in the
luteal vs follicular phase, learning curve by cycle number. All data SIMULATED; parameters labelled below.
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from bw.config import RES, FIG, RANDOM_SEED
from bw.loaders import load_cycles

CUTS = [0.40, 0.55, 0.70, 0.85, 1.0001]
L_DATA = None


def simulate(n_women=300, days=300, p_resp=0.65, amp=1.0, phi=0.3, hr_signal=0.15, luteal_hr=0.4, seed=0, cyc_sd=2.2):
    global L_DATA
    rng = np.random.default_rng(RANDOM_SEED + seed)
    if L_DATA is None:
        L = pd.to_numeric(load_cycles()["cycle_length"], errors="coerce").dropna()
        L_DATA = L[(L >= 21) & (L <= 45)].values
    rows = []
    for w in range(n_women):
        resp = rng.random() < p_resp
        a = amp * rng.uniform(0.5, 1.5) if resp else 0.0
        w2 = rng.uniform(0, 1)                                   # weight of the early-luteal peak
        mean_len = rng.choice(L_DATA); t = 0; cyc = 0
        s = 0.0
        while t < days + 1:
            cl = int(np.clip(round(rng.normal(mean_len, cyc_sd)), 21, 45))
            lut = int(np.clip(round(rng.normal(13.5, 1.5)), 10, 17)); ov = cl - lut
            for k in range(cl):
                if t + k > days: break
                peri = max(np.exp(-0.5 * ((cl - k) / 2.5) ** 2), np.exp(-0.5 * (k / 2.0) ** 2))
                post = np.exp(-0.5 * ((k - ov - 3) / 2.5) ** 2)
                s = phi * s + rng.normal(0, 1)
                rows.append({"pid": w, "day": t + k, "cyc": cyc, "k": k, "cl": cl, "ov": ov, "resp": int(resp),
                             "luteal": int(k >= ov), "x": s + a * (peri + w2 * post)})
            t += cl; cyc += 1
    d = pd.DataFrame(rows)
    g = d.groupby("pid")
    d["hard"] = (d["x"] >= g["x"].transform(lambda v: v.quantile(0.8))).astype(int)
    d["c"] = d["x"] + rng.normal(0, 0.5, len(d))                      # evening check-in (observed)
    d.loc[rng.random(len(d)) < 0.2, "c"] = np.nan                     # 20% missed check-ins
    nxt = g["x"].shift(-1).fillna(0)
    d["rhr"] = rng.normal(0, 1, len(d)) + luteal_hr * d["luteal"] + hr_signal * nxt
    # realized perimenstrual risk ratio among responders (to anchor the scenario)
    peri_days = (d["k"] <= 2) | (d["cl"] - d["k"] <= 3)
    r = d[d.resp == 1]; pr = peri_days[d.resp == 1]
    rr = r.loc[pr, "hard"].mean() / max(r.loc[~pr, "hard"].mean(), 1e-9)
    return d, float(rr)


def features(d):
    d = d.sort_values(["pid", "day"]).reset_index(drop=True)
    g = d.groupby("pid")
    mu = g["c"].transform(lambda v: v.shift(1).expanding(5).mean()); sd = g["c"].transform(lambda v: v.shift(1).expanding(5).std())
    d["cz"] = ((d["c"] - mu) / sd).clip(-5, 5)
    mu = g["rhr"].transform(lambda v: v.shift(1).rolling(28, min_periods=7).mean()); sd = g["rhr"].transform(lambda v: v.shift(1).rolling(28, min_periods=7).std())
    d["hrz"] = ((d["rhr"] - mu) / sd).clip(-5, 5)
    # --- phase of TOMORROW: oracle and calendar estimate
    d["k1"] = g["k"].shift(-1); d["cl1"] = g["cl"].shift(-1); d["ov1"] = g["ov"].shift(-1); d["cyc1"] = g["cyc"].shift(-1)
    d["y"] = g["hard"].shift(-1); d["lut1"] = g["luteal"].shift(-1)
    est = []
    for pid, p in d.groupby("pid"):
        done = p.drop_duplicates("cyc")[["cyc", "cl"]].set_index("cyc")["cl"]
        prev_mean = done.expanding().mean().shift(1)                 # mean length of completed previous cycles
        est.append(p["cyc1"].map(prev_mean).fillna(29.0))           # population fallback in cycle 1
    d["Lhat"] = pd.concat(est)
    dsl = d["k1"] + 1                                                # days since period start (known from log)
    d["phi_hat"] = np.minimum(dsl / d["Lhat"], 0.999)
    d["phi_true"] = (d["k1"] + 1) / d["cl1"]
    d["peri_hat"] = ((dsl <= 3) | (d["Lhat"] - dsl <= 3)).astype(float)
    d["lut_hat"] = (dsl > d["Lhat"] - 14).astype(float)
    for tag in ("hat", "true"):
        ph = d[f"phi_{tag}"]
        for h in (1, 2):
            d[f"s{h}_{tag}"] = np.sin(2 * np.pi * h * ph); d[f"c{h}_{tag}"] = np.cos(2 * np.pi * h * ph)
        # personal cycle map: her own past check-in z in this phase bin (10 bins), shrunk toward 0 (k = 8)
        b = np.floor(ph * 10).clip(0, 9)
        today_bin = np.floor((d["k"] + 1) / (d["Lhat"] if tag == "hat" else d["cl"]) * 10).clip(0, 9)
        mp = np.full(len(d), np.nan)
        for pid, idx in d.groupby("pid").indices.items():
            sums = np.zeros(10); cnt = np.zeros(10)
            cz = d["cz"].values[idx]; tb = today_bin.values[idx]; nb = b.values[idx]
            for j in range(len(idx)):
                if not np.isnan(nb[j]):
                    bb = int(nb[j]); mp[idx[j]] = sums[bb] / (cnt[bb] + 8.0)
                if not np.isnan(cz[j]) and not np.isnan(tb[j]):           # update after using (past only)
                    sums[int(tb[j])] += cz[j]; cnt[int(tb[j])] += 1
        d[f"map_{tag}"] = mp
    return d.dropna(subset=["y", "hrz", "k1"])


BASE = ["cz", "hrz"]
VARIANTS = {
    "A cycle-blind": BASE,
    "B 2-bin phase (v1.3)": BASE + ["peri_hat", "lut_hat"],
    "C smooth cycle features": BASE + ["s1_hat", "c1_hat", "s2_hat", "c2_hat"],
    "D personal cycle map": BASE + ["map_hat"],
    "E smooth + personal map": BASE + ["s1_hat", "c1_hat", "s2_hat", "c2_hat", "map_hat"],
    "C* smooth, true phase": BASE + ["s1_true", "c1_true", "s2_true", "c2_true"],
    "E* smooth + map, true phase": BASE + ["s1_true", "c1_true", "s2_true", "c2_true", "map_true"],
}


def evaluate(d):
    d = d.copy(); d["pos"] = d.groupby("pid").cumcount() / d.groupby("pid")["y"].transform("size")
    preds = {}
    te_all = []
    for k in range(len(CUTS) - 1):
        tr = d[d.pos < CUTS[k]]; te = d[(d.pos >= CUTS[k]) & (d.pos < CUTS[k + 1])].copy()
        st = tr.groupby("pid")["y"].agg(["sum", "count"]); gm = tr["y"].mean()
        te["p_ref"] = te["pid"].map((st["sum"] + 20 * gm) / (st["count"] + 20)).values
        for name, f in VARIANTS.items():
            m = LogisticRegression(max_iter=2000).fit(tr[f].fillna(0), tr["y"])
            te[name] = m.predict_proba(te[f].fillna(0))[:, 1]
            te[name + "_thr"] = np.quantile(m.predict_proba(tr[f].fillna(0))[:, 1], 6 / 7)
        te_all.append(te)
    te = pd.concat(te_all)
    rows = []; pp_store = {}
    for name in VARIANTS:
        pp = te.groupby("pid").apply(lambda v: roc_auc_score(v.y, v[name]) if v.y.nunique() == 2 else np.nan)
        pp_store[name] = pp
        resp = te.groupby("pid")["resp"].first()
        b_m = te.groupby("pid").apply(lambda v: ((v[name] - v.y) ** 2).sum()); b_r = te.groupby("pid").apply(lambda v: ((v.p_ref - v.y) ** 2).sum())
        a = te[name] >= te[name + "_thr"]; fa = a & (te.y == 0); lut = te.lut1 == 1
        rows.append({"variant": name,
                     "pp_auroc_responders": round(float(pp[resp == 1].median()), 3),
                     "pp_auroc_nonresponders": round(float(pp[resp == 0].median()), 3),
                     "brier_skill_responders": round(float(1 - b_m[resp == 1].sum() / b_r[resp == 1].sum()), 3),
                     "brier_skill_nonresponders": round(float(1 - b_m[resp == 0].sum() / b_r[resp == 0].sum()), 3),
                     "false_alarms_wk_luteal": round(7 * fa[lut].sum() / lut.sum(), 2),
                     "false_alarms_wk_follicular": round(7 * fa[~lut].sum() / (~lut).sum(), 2),
                     "precision": round(float(te.y[a].mean()), 3)})
    R = pd.DataFrame(rows)
    base = pp_store["A cycle-blind"]
    R["p_vs_blind_responders"] = [None if n.startswith("A ") else round(float(wilcoxon((pp_store[n] - base)[resp == 1].dropna()).pvalue), 4) for n in VARIANTS]
    # learning curve: personal map by cycle number (calendar)
    lc = []
    for c, v in te[te.resp == 1].groupby(te["cyc1"].clip(upper=6)):
        for name in ["A cycle-blind", "C smooth cycle features", "D personal cycle map", "E smooth + personal map"]:
            pp = v.groupby("pid").apply(lambda u: roc_auc_score(u.y, u[name]) if u.y.nunique() == 2 and len(u) >= 8 else np.nan).dropna()
            lc.append({"cycle": int(c) + 1, "variant": name, "pp_auroc_responders": round(float(pp.median()), 3), "n": int(len(pp))})
    return R, pd.DataFrame(lc)


SCEN = {"main: 65% of women respond, moderate effect": dict(p_resp=0.65, amp=1.0),
        "few responders: 35% respond": dict(p_resp=0.35, amp=1.0),
        "strong (PMDD-like) effect, 65% respond": dict(p_resp=0.65, amp=2.0),
        # real-data settings (phase 13, fem-state): 15% of women worse by > 0.5 SD before the period, 35% by > 0.3 SD;
        # a woman's cycle length varies by SD 3.2 days (fem-state) to 3.5 (menstruationdata.csv)
        "real: 15% respond, cycle SD 3.2": dict(p_resp=0.15, amp=1.0, cyc_sd=3.2),
        "real: 35% respond, cycle SD 3.2": dict(p_resp=0.35, amp=1.0, cyc_sd=3.2),
        "real: 15% respond, strong effect, cycle SD 3.2": dict(p_resp=0.15, amp=2.0, cyc_sd=3.2)}

if __name__ == "__main__":
    # usage: python scripts/phase8c_cycle_v2.py <0|1|2|combine>   (one scenario per call keeps each run short)
    arg = sys.argv[1] if len(sys.argv) > 1 else "combine"
    pd.set_option("display.width", 300)
    if arg != "combine":
        i = int(arg); sname, kw = list(SCEN.items())[i]
        d, rr = simulate(seed=i, **kw)
        R, LC = evaluate(features(d))
        R.insert(0, "scenario", sname); R.insert(1, "realized_rr_responders", round(rr, 2)); LC.insert(0, "scenario", sname)
        R.to_csv(RES / f"phase8c_part{i}.csv", index=False); LC.to_csv(RES / f"phase8c_lc_part{i}.csv", index=False)
        print(sname, "| realized perimenstrual RR (responders):", round(rr, 2))
        print(R.drop(columns=["scenario", "realized_rr_responders"]).to_string(index=False))
        print(LC.pivot_table(index="cycle", columns="variant", values="pp_auroc_responders").to_string())
    else:
        A = pd.concat([pd.read_csv(RES / f"phase8c_part{i}.csv") for i in range(len(SCEN))])
        A.to_csv(RES / "phase8c_cycle_v2_SIMULATED.csv", index=False)
        L = pd.concat([pd.read_csv(RES / f"phase8c_lc_part{i}.csv") for i in range(len(SCEN))])
        L.to_csv(RES / "phase8c_learning_curve_SIMULATED.csv", index=False)
        print(A.to_string(index=False))
