"""Phase 13: real cycle data from 'fem-state' (Hugging Face 'CycleBench Wearable Symptom Log Dataset', dethor070/fem-state).

Provenance note (keep in every report): the uploader states no source, collection method or ethics approval; the card
says only "anonymized, multi-modal symptom and wearable logs collected for menstrual health research" (licence tag
'openrail', uploaded 2026-09-29). Its structure (43 people, 23 with ~90 days and ~20 with a second ~90-day stretch,
5,665 days, glucose, wrist temperature, Fitbit stress score, hormone-style phases) is similar to mcPHASES. Ali checked
the source and decided to use it. Raw rows stay on this computer; only aggregates are written to reports/.

What the files contain: one CSV per person, one row per day in time order, NO dates. 11 symptom ratings (0-6),
Fitbit-style sleep, resting HR, HRV, steps, stress score, wrist-temperature change, glucose, weekend flag and a phase
label (Menstrual / Follicular / Fertility / Luteal; the card says the phase is 'inferred').

Cleaning (our choices, documented):
- 0 in resting HR, HRV and stress score = missing (a real value cannot be 0); steps > 100,000 = missing.
- Glucose: a person whose median is > 20 is taken to be in mg/dL and divided by 18 (others are mmol/L). Not used in
  the forecast (it is not a watch signal).
- Symptom values that are not whole numbers were filled in by the uploader (imputed) -> treated as missing.
- Sleep minutes: about a quarter of people have values of 1,000-3,000 min/day (probably summed sleep records); we
  only use sleep within-person (z-scores per person and stretch), so the scale does not matter, but sleep minutes
  are not compared between people.
- People with > 150 rows have a second stretch; the break is not marked. We assume it starts at row 90 (the first
  stretch of everyone else is 90 rows, and two period starts 4-13 days apart around rows 83-96 show the join).
  Rolling baselines and cycles restart at the break; no cycle crosses it.
Targets: 'harder day' score = mean of mood swings, stress and fatigue (closest to the app check-in: mood, calm,
energy); 'body symptoms' = mean of cramps, bloating, headaches, sore breasts.

Usage: python scripts/phase13_femstate.py <effects|phase|forecast|medcheck|all> [fresh]
"""
import sys, json, glob, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from bw.config import DATASETS, RES, FIG, RANDOM_SEED

warnings.filterwarnings("ignore")
SYM = ["headaches", "cramps", "sorebreasts", "fatigue", "sleepissue", "moodswing", "stress", "foodcravings",
       "indigestion", "bloating", "appetite"]
MOOD = ["moodswing", "stress", "fatigue"]
BODY = ["cramps", "bloating", "headaches", "sorebreasts"]
WATCH = ["rhr", "hrv", "temp", "sleep_min", "sleep_eff", "steps", "fitbit_stress"]
CUTS = [0.40, 0.55, 0.70, 0.85, 1.0001]
BREAK = 90


FRESH = "fresh" in sys.argv     # robustness: drop symptom rows that repeat yesterday's exactly (likely carried over)
TAG = "_fresh" if FRESH else ""


def load():
    root = sorted(glob.glob(str(DATASETS / "datasets--dethor070--fem-state" / "snapshots" / "*" / "data")))[-1]
    parts = []
    for f in sorted(glob.glob(root + "/client_*.csv")):
        p = pd.read_csv(f)
        p["pid"] = Path(f).stem.replace("client_", "")
        p["t"] = np.arange(len(p))
        p["seg"] = ((p["t"] >= BREAK) & (len(p) > 150)).astype(int)
        parts.append(p)
    d = pd.concat(parts, ignore_index=True)
    d = d.rename(columns={**{f"{s}_ord": s for s in SYM}, "resting_hr": "rhr", "hrv_rmssd": "hrv",
                          "wrist_temp_delta": "temp", "sleep_minutes": "sleep_min", "sleep_efficiency": "sleep_eff",
                          "steps_sum": "steps", "stress_score_mean": "fitbit_stress", "glucose_mean": "glucose"})
    for c in ["rhr", "hrv", "fitbit_stress"]:
        d.loc[d[c] <= 0, c] = np.nan
    d.loc[d["steps"] > 100_000, "steps"] = np.nan
    mg = d.groupby("pid")["glucose"].transform("median") > 20
    d.loc[mg, "glucose"] = d.loc[mg, "glucose"] / 18.0
    raw = d[SYM].copy()
    d["sym_repeat"] = (raw.eq(raw.groupby(d["pid"]).shift(1))).all(axis=1) & raw.notna().all(axis=1) & (d["t"] > 0)
    imputed = d[SYM].apply(lambda s: s % 1 != 0)
    if FRESH:
        imputed = imputed | d["sym_repeat"].values[:, None]
    d["sym_imputed_share"] = imputed.mean(axis=1)
    d[SYM] = d[SYM].mask(imputed)
    d["mood"] = d[MOOD].mean(axis=1).where(d[MOOD].notna().sum(axis=1) >= 2)
    d["body"] = d[BODY].mean(axis=1).where(d[BODY].notna().sum(axis=1) >= 2)
    d["ps"] = d["pid"] + "_" + d["seg"].astype(str)
    # period starts (first day of a Menstrual run, not at the very first row of a stretch: start unknown there)
    d["men"] = (d["phase"] == "Menstrual").astype(int)
    first = d.groupby("ps")["t"].transform("min") == d["t"]
    d["start"] = ((d["men"] == 1) & (d.groupby("ps")["men"].shift(1).fillna(0) == 0) & ~first).astype(int)
    d["cyc"] = d.groupby("ps")["start"].cumsum()
    d.loc[d.groupby("ps")["start"].cumsum() == 0, "cyc"] = -1           # before the first observed start
    d["dsl"] = d.groupby(["ps", "cyc"]).cumcount() + 1                  # cycle day (1 = first period day)
    d.loc[d["cyc"] < 0, "dsl"] = np.nan
    # cycle lengths: completed cycles only (start -> next start inside the same stretch)
    L = []
    for ps, p in d.groupby("ps"):
        st = p.loc[p.start == 1, "t"].values
        for i in range(len(st) - 1):
            L.append({"pid": p.pid.iloc[0], "ps": ps, "cyc": i + 1, "len": int(st[i + 1] - st[i]), "end_t": int(st[i + 1])})
    return d, pd.DataFrame(L)


def zfull(d, cols):
    g = d.groupby("ps")
    for c in cols:
        d[c + "_zf"] = (d[c] - g[c].transform("mean")) / g[c].transform("std").replace(0, np.nan)
    return d


def boot_ci(x, n=2000, seed=RANDOM_SEED):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 3:
        return [np.nan, np.nan]
    rng = np.random.default_rng(seed)
    m = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return [round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)]


# ------------------------------------------------------------------ 1. what the cycle really does
def effects():
    d, L = load()
    cols = ["mood", "body"] + SYM + WATCH
    d = zfull(d, cols)
    info = {"people": int(d.pid.nunique()), "stretches": int(d.ps.nunique()), "days": int(len(d)),
            "days_with_mood_score": int(d["mood"].notna().sum()),
            "share_symptom_values_imputed_by_uploader": round(float(d["sym_imputed_share"].mean()), 3),
            "share_days_all_11_symptoms_same_as_yesterday": round(float(d["sym_repeat"].mean()), 3),
            "fresh_only": FRESH,
            "completed_cycles": int(len(L)),
            "cycle_len_pct_5_25_50_75_95": [float(v) for v in np.percentile(L["len"], [5, 25, 50, 75, 95])],
            "within_woman_cycle_sd_median": round(float(L.groupby("pid")["len"].std().median()), 2),
            "women_with_2plus_cycles": int((L.groupby("pid").size() >= 2).sum())}
    # phase means of within-person z (per person first, then across people)
    rows = []
    pm = d.groupby(["pid", "phase"])[[c + "_zf" for c in cols]].mean()
    for c in cols:
        t = pm[c + "_zf"].unstack()
        for ph in ["Menstrual", "Follicular", "Fertility", "Luteal"]:
            rows.append({"variable": c, "phase": ph, "mean_z": round(float(t[ph].mean()), 3), "ci95": boot_ci(t[ph]),
                         "people": int(t[ph].notna().sum())})
        for a, b in [("Luteal", "Follicular"), ("Menstrual", "Follicular")]:
            diff = (t[a] - t[b]).dropna()
            rows.append({"variable": c, "phase": f"{a} - {b}", "mean_z": round(float(diff.mean()), 3),
                         "ci95": boot_ci(diff), "people": int(len(diff)),
                         "share_people_higher": round(float((diff > 0).mean()), 3),
                         "wilcoxon_p": round(float(wilcoxon(diff).pvalue), 4) if len(diff) >= 6 else None})
    E = pd.DataFrame(rows)
    E.to_csv(RES / f"phase13_phase_effects{TAG}.csv", index=False)
    # raw-unit luteal - follicular for watch signals (per person, then median)
    raw = {}
    for c in ["temp", "rhr", "hrv"]:
        t = d.groupby(["pid", "phase"])[c].mean().unstack()
        diff = (t["Luteal"] - t["Follicular"]).dropna()
        raw[c] = {"median_luteal_minus_follicular": round(float(diff.median()), 3), "ci95_mean": boot_ci(diff),
                  "share_people_higher_in_luteal": round(float((diff > 0).mean()), 3), "people": int(len(diff))}
    info["raw_units_luteal_minus_follicular"] = raw
    # around the period start: days -10..+10, mean z across people
    ev = []
    for ps, p in d.groupby("ps"):
        for s in p.loc[p.start == 1, "t"].values:
            w = p[(p.t >= s - 10) & (p.t <= s + 10)].copy(); w["rel"] = w.t - s; ev.append(w)
    W = pd.concat(ev)
    curve = W.groupby(["pid", "rel"])[[c + "_zf" for c in ["mood", "body", "temp", "rhr", "hrv", "sleep_min"]]].mean() \
        .groupby("rel").mean().round(3)
    curve.columns = [c.replace("_zf", "") for c in curve.columns]
    curve.to_csv(RES / f"phase13_around_period_start{TAG}.csv")
    # each woman's premenstrual change in the mood score: days -7..-1 vs days +4..+10 (C-PASS-style windows)
    per = []
    for pid, w in W.groupby("pid"):
        pre = w.loc[(w.rel >= -7) & (w.rel <= -1), "mood_zf"]; post = w.loc[(w.rel >= 4) & (w.rel <= 10), "mood_zf"]
        if pre.notna().sum() >= 5 and post.notna().sum() >= 5:
            per.append(pre.mean() - post.mean())
    per = np.array(per)
    info["premenstrual_mood_change_per_woman"] = {
        "women": int(len(per)), "median_sd": round(float(np.median(per)), 3), "ci95_mean": boot_ci(per),
        "share_worse_before_period": round(float((per > 0).mean()), 3),
        "share_change_over_0.5sd": round(float((per > 0.5).mean()), 3),
        "share_change_over_0.3sd": round(float((per > 0.3).mean()), 3)}
    (RES / f"phase13_info{TAG}.json").write_text(json.dumps(info, indent=1))
    # figure
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for c, col in [("mood", "#c4620f"), ("body", "#7a4bd1")]:
        ax[0].plot(curve.index, curve[c], color=col, lw=2, label={"mood": "mood swings, stress, fatigue", "body": "body symptoms"}[c])
    for c, col in [("temp", "#2f4fd1"), ("rhr", "#1d8a5a"), ("hrv", "#888888")]:
        ax[1].plot(curve.index, curve[c], color=col, lw=2, label={"temp": "wrist temperature", "rhr": "resting heart rate", "hrv": "HRV"}[c])
    for a, t in zip(ax, ["How she feels", "What the watch measures"]):
        a.axvline(0, color="k", lw=0.8, ls="--"); a.axhline(0, color="k", lw=0.5); a.set_title(t)
        a.set_xlabel("days from period start"); a.set_ylabel("vs her own average (SD)"); a.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / f"phase13_around_period{TAG}.png", dpi=150)
    pd.set_option("display.width", 250)
    print(json.dumps(info, indent=1))
    print(E[E.phase.str.contains(" - ")].to_string(index=False))
    print(curve.loc[[-10, -7, -5, -3, -2, -1, 0, 1, 2, 3, 5, 7, 10]].to_string())


# ------------------------------------------------------------------ real-time features (past only)
def realtime(d, L):
    d = d.sort_values(["ps", "t"]).reset_index(drop=True)
    g = d.groupby("ps")
    for c in WATCH:
        mu = g[c].transform(lambda s: s.shift(1).rolling(28, min_periods=7).mean())
        sd = g[c].transform(lambda s: s.shift(1).rolling(28, min_periods=7).std())
        d[c + "_z"] = ((d[c] - mu) / sd.replace(0, np.nan)).clip(-5, 5)
        for w, mp in [(3, 1), (7, 3)]:
            d[f"{c}_z_m{w}"] = g[c + "_z"].transform(lambda s: s.rolling(w, min_periods=mp).mean())
    # estimated cycle length: mean of her completed cycles that ended by today (any stretch); fallback 29
    d["Lhat"] = 29.0
    for pid, idx in d.groupby("pid").indices.items():
        lp = L[L.pid == d.pid.iloc[idx[0]]]
        if len(lp) == 0:
            continue
        for j in idx:
            done = lp[(lp.ps != d.ps.iat[j]) | (lp.end_t <= d.t.iat[j])]
            done = done[(done.ps < d.ps.iat[j]) | (done.end_t <= d.t.iat[j])]
            if len(done):
                d.at[j, "Lhat"] = float(done["len"].mean())
    # calendar position of TOMORROW, known tonight: today's cycle day + 1
    dsl1 = d["dsl"] + 1
    d["phi_hat"] = np.minimum(dsl1 / d["Lhat"], 0.999)
    d["peri_hat"] = ((dsl1 <= 3) | (d["Lhat"] - dsl1 <= 3)).astype(float).where(dsl1.notna())
    d["lut_hat"] = (dsl1 > d["Lhat"] - 14).astype(float).where(dsl1.notna())
    for h in (1, 2):
        d[f"s{h}_hat"] = np.sin(2 * np.pi * h * d["phi_hat"]); d[f"c{h}_hat"] = np.cos(2 * np.pi * h * d["phi_hat"])
    d["phi_today"] = np.minimum(d["dsl"] / d["Lhat"], 0.999)
    d["has_cal"] = d["dsl"].notna().astype(float)
    return d


# ------------------------------------------------------------------ 2. can the watch find the phase?
def phase():
    d, L = load()
    d = realtime(d, L)
    wf = [f"{c}_z" for c in ["temp", "rhr", "hrv", "sleep_min", "sleep_eff"]] + \
         [f"{c}_z_m{w}" for c in ["temp", "rhr", "hrv"] for w in (3, 7)]
    cal = ["s1_today", "c1_today", "s2_today", "c2_today"]
    for h in (1, 2):
        d[f"s{h}_today"] = np.sin(2 * np.pi * h * d["phi_today"]); d[f"c{h}_today"] = np.cos(2 * np.pi * h * d["phi_today"])
    u = d[d.dsl.notna() & d[["temp_z", "rhr_z"]].notna().all(axis=1)].copy()
    out = {}
    gkf = GroupKFold(n_splits=5)
    # (a) luteal vs follicular
    b = u[u.phase.isin(["Luteal", "Follicular"])].copy(); b["y"] = (b.phase == "Luteal").astype(int)
    for name, f in [("watch only", wf), ("calendar only", cal), ("watch + calendar", wf + cal)]:
        p = np.zeros(len(b))
        for tr, te in gkf.split(b, b.y, b.pid):
            m = LogisticRegression(max_iter=2000).fit(b.iloc[tr][f].fillna(0), b.y.iloc[tr])
            p[te] = m.predict_proba(b.iloc[te][f].fillna(0))[:, 1]
        b["p"] = p
        pp = b.groupby("pid").apply(lambda v: roc_auc_score(v.y, v.p) if v.y.nunique() == 2 and len(v) >= 20 else np.nan).dropna()
        out[f"luteal_vs_follicular | {name}"] = {"pooled_auroc": round(float(roc_auc_score(b.y, p)), 3),
                                                  "pp_auroc_median": round(float(pp.median()), 3), "people": int(len(pp)),
                                                  "days": int(len(b))}
    # (b) all four phases, accuracy (people kept out of training)
    lab = u.phase.values
    for name, f in [("watch only", wf), ("calendar only", cal), ("watch + calendar", wf + cal)]:
        pred = np.empty(len(u), dtype=object)
        for tr, te in gkf.split(u, lab, u.pid):
            m = LogisticRegression(max_iter=3000).fit(u.iloc[tr][f].fillna(0), lab[tr])
            pred[te] = m.predict(u.iloc[te][f].fillna(0))
        out[f"four_phases_accuracy | {name}"] = round(float((pred == lab).mean()), 3)
    out["four_phases_accuracy | always guess most common phase"] = round(float(pd.Series(lab).value_counts(normalize=True).iloc[0]), 3)
    (RES / f"phase13_phase_detection{TAG}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


# ------------------------------------------------------------------ 3. does knowing the cycle improve the forecast?
def forecast():
    d, L = load()
    d = realtime(d, L)
    g = d.groupby("ps")
    parts = []
    for ps, p in d.groupby("ps"):
        p = p.copy(); lab = p["mood"].dropna()
        if len(lab) < 30:
            continue
        thr = lab.shift(1).rolling(28, min_periods=10).quantile(0.8); med = lab.shift(1).rolling(28, min_periods=10).median()
        mu = lab.shift(1).rolling(28, min_periods=10).mean(); sd = lab.shift(1).rolling(28, min_periods=10).std().replace(0, np.nan)
        p["hard"] = ((lab >= thr) & (lab > med)).astype(float).where(thr.notna()).reindex(p.index)
        p["checkin_z"] = ((lab - mu) / sd).clip(-5, 5).reindex(p.index)
        p["y"] = p["hard"].shift(-1)
        p["phase1"] = p["phase"].shift(-1)
        parts.append(p)
    d = pd.concat(parts, ignore_index=True)
    for ph in ["Menstrual", "Follicular", "Fertility", "Luteal"]:
        d[f"true_{ph}"] = (d["phase1"] == ph).astype(float)
    # personal cycle map (calendar position): her own past check-in z in this bin of the cycle, shrunk toward 0 (k = 8)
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
    d["checkin_missing"] = d["checkin_z"].isna().astype(float)
    watch = [f"{c}_z" for c in WATCH] + [f"{c}_z_m{w}" for c in WATCH for w in (3, 7)]
    base = ["checkin_z", "hard", "checkin_missing", "mood_pmean", "is_weekend"]
    calf = ["s1_hat", "c1_hat", "s2_hat", "c2_hat", "peri_hat", "lut_hat", "has_cal"]
    true = [f"true_{ph}" for ph in ["Menstrual", "Fertility", "Luteal"]]
    V = {"A check-in + watch (cycle-blind)": base + watch,
         "B A + calendar cycle position": base + watch + calf,
         "C A + personal cycle map": base + watch + ["map_hat"],
         "D A + calendar + personal map": base + watch + calf + ["map_hat"],
         "E* A + true phase tomorrow (upper bound)": base + watch + true,
         "W watch only (no check-in)": watch + ["is_weekend"],
         "W+ watch + calendar + map (no check-in)": watch + ["is_weekend"] + calf + ["map_hat"]}
    u = d[d.y.notna()].copy()
    u["pos"] = u.groupby("ps").cumcount() / u.groupby("ps")["y"].transform("count")
    te_all = []
    for k in range(len(CUTS) - 1):
        tr = u[u.pos < CUTS[k]]; te = u[(u.pos >= CUTS[k]) & (u.pos < CUTS[k + 1])].copy()
        st = tr.groupby("ps")["y"].agg(["sum", "count"]); gm = tr["y"].mean()
        te["p_ref"] = te["ps"].map((st["sum"] + 20 * gm) / (st["count"] + 20)).fillna(gm).values
        rates = tr.groupby(tr["hard"].fillna(-1))["y"].mean()
        te["p_persist"] = te["hard"].fillna(-1).map(rates).fillna(gm).values
        for name, f in V.items():
            mu = tr[f].mean(); sd = tr[f].std().replace(0, 1).fillna(1)
            Z = lambda x: ((x[f] - mu) / sd).fillna(0.0).values
            m = LogisticRegression(C=0.3, max_iter=3000).fit(Z(tr), tr["y"])
            te[name] = m.predict_proba(Z(te))[:, 1]
        te_all.append(te)
    te = pd.concat(te_all)
    names = ["p_persist"] + list(V)
    pp, rows = {}, []
    for name in names:
        a = te.groupby("pid").apply(lambda v: roc_auc_score(v.y, v[name]) if v.y.nunique() == 2 and len(v) >= 10 else np.nan)
        pp[name] = a
        bm = te.groupby("pid").apply(lambda v: ((v[name] - v.y) ** 2).sum()); br = te.groupby("pid").apply(lambda v: ((v.p_ref - v.y) ** 2).sum())
        dif = (br - bm) / te.groupby("pid").size()
        rows.append({"variant": "persistence (today hard -> tomorrow hard)" if name == "p_persist" else name,
                     "people_auroc": int(a.notna().sum()), "pp_auroc_median": round(float(a.median()), 3),
                     "pp_auroc_iqr": [round(float(a.quantile(.25)), 3), round(float(a.quantile(.75)), 3)],
                     "p_auroc_vs_0.5": round(float(wilcoxon(a.dropna() - 0.5).pvalue), 4),
                     "brier_skill": round(float(1 - bm.sum() / br.sum()), 4),
                     "share_people_better_than_own_rate": round(float((dif > 0).mean()), 3)})
    R = pd.DataFrame(rows)
    A = pp["A check-in + watch (cycle-blind)"]
    R["auroc_gain_vs_A_median"] = [None if n in ("p_persist", "A check-in + watch (cycle-blind)") or n.startswith("W") else
                                   round(float((pp[n] - A).median()), 3) for n in names]
    R["p_vs_A"] = [None if n in ("p_persist", "A check-in + watch (cycle-blind)") or n.startswith("W") else
                   round(float(wilcoxon((pp[n] - A).dropna()).pvalue), 4) for n in names]
    W0 = pp["W watch only (no check-in)"]; W1 = pp["W+ watch + calendar + map (no check-in)"]
    R.loc[R.variant.str.startswith("W+"), "auroc_gain_vs_A_median"] = round(float((W1 - W0).median()), 3)
    R.loc[R.variant.str.startswith("W+"), "p_vs_A"] = round(float(wilcoxon((W1 - W0).dropna()).pvalue), 4)
    meta = {"people": int(te.pid.nunique()), "test_days": int(len(te)), "base_rate": round(float(te.y.mean()), 3),
            "note": "W+ gain and p are vs W (watch only), not vs A"}
    R.to_csv(RES / f"phase13_forecast{TAG}.csv", index=False)
    (RES / f"phase13_forecast_meta{TAG}.json").write_text(json.dumps(meta, indent=1))
    pd.set_option("display.width", 300)
    print(json.dumps(meta)); print(R.to_string(index=False))


# ------------------------------------------------------------------ 4. does the cycle cause false alarms in the HR check?
def medcheck(trials=15, seed=0):
    """App flag 'heart rate after ADHD medication change' (bw/flags.py) at random dates with NO real change.
    Unadjusted vs cycle-adjusted (her own past luteal/menstrual/... offset, learned only from days before the check, is
    subtracted first). Also detection of an added +5 bpm rise."""
    from bw import flags as F
    d, L = load()
    rng = np.random.default_rng(RANDOM_SEED + seed)
    rows = []
    for ps, p in d.groupby("ps"):
        p = p.sort_values("t")
        idx = pd.date_range("2022-01-01", periods=len(p), freq="D")
        s = pd.Series(p["rhr"].values, index=idx); ph = pd.Series(p["phase"].values, index=idx)
        if s.notna().sum() < 60 or len(s) < 80:
            continue
        lo, hi = idx[0] + pd.Timedelta(days=55), idx[-1] - pd.Timedelta(days=17)
        if hi <= lo:
            continue
        for _ in range(trials):
            t = lo + pd.Timedelta(days=int(rng.integers(0, (hi - lo).days + 1)))
            hist = s[s.index < t]
            off = (hist.groupby(ph[hist.index]).mean() - hist.mean())       # her phase offsets, past only
            adj = s - ph.map(off).fillna(0).values
            bef = ph[(ph.index >= t - pd.Timedelta(days=14)) & (ph.index < t)]
            aft = ph[(ph.index >= t + pd.Timedelta(days=3)) & (ph.index <= t + pd.Timedelta(days=16))]
            shift = (aft == "Luteal").mean() - (bef == "Luteal").mean()
            for add in (0, 5):
                for name, x in [("unadjusted", s), ("cycle-adjusted", adj)]:
                    y = x.copy(); y[y.index >= t + pd.Timedelta(days=1)] += add
                    f = F.med_change_flag(y, t)
                    rows.append({"ps": ps, "add": add, "method": name, "flag": int(f is not None),
                                 "into_luteal": int(shift >= 0.5), "out_of_luteal": int(shift <= -0.5)})
    R = pd.DataFrame(rows)
    out = {}
    for (add, m), v in R.groupby(["add", "method"]):
        key = f"{'false alarm' if add == 0 else 'detects +5 bpm'} | {m}"
        out[key] = {"all": round(float(v.flag.mean()), 3),
                    "checks_moving_into_luteal": round(float(v[v.into_luteal == 1].flag.mean()), 3),
                    "checks_moving_out_of_luteal": round(float(v[v.out_of_luteal == 1].flag.mean()), 3),
                    "n": int(len(v)), "n_into_luteal": int(v.into_luteal.sum())}
    (RES / f"phase13_medcheck{TAG}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    if arg == "medcheck": medcheck()
    if arg in ("effects", "all"): effects()
    if arg in ("phase", "all"): phase()
    if arg in ("forecast", "all"): forecast()
