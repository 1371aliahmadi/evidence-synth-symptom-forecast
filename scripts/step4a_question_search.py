"""Step 4a: question search on REAL data (Ali, 9 Dec 2026). Which self-rated symptoms can be forecast, how far ahead, from what?
Real data stays on the laptop; only results (numbers) are written.

Rules fixed BEFORE running (docs/STEP4A_PLAN.md):
- Target per symptom: her own "hard" event = the symptom (turned so higher = worse) is in her worst 20% of her previous 28 days
  (at least 10 rated days) and above their median. Variants for the overall 'badness' score only: worst 30% / 28 days,
  worst 20% / 14 days (min 7 rated days).
- When: now (evening of day t, without day t's ratings; watch: last night's sleep and night signals + earlier days),
  +1, +2, +3 days, any day in the next 3 (at least 2 of the 3 days rated).
- Inputs: watch (signals + phone in Finnish + cycle in fem-state), checkin (history of all the dataset's ratings), both.
- Models: logistic (C = 0.1) and LightGBM (200 trees, learning rate 0.05, 15 leaves), fixed, no tuning.
- Baseline rule: how bad her latest rating is vs her own previous 28 days (share of days lower, bw/model/features.py _past_pct,
  the same function as all earlier results); for 'now' that is yesterday's. Fix 9 Dec: v1 counted ties as lower (bug).
- People split 50/50 per dataset (seed 20261209): A = search, B = confirm. Search scores are out-of-fold on A
  (5 person folds; leave-one-person-out below 10 people). Confirmation: train on all of A, test once on B.
- Testable only with >= 8 people in A holding both outcomes and >= 50 events.
- Winner (on A): AUROC >= 0.60, gain over the rule with person-bootstrap 95% CI above 0, BH q < 0.05 across every test run.
  Confirmed winner: gain over the rule on B with 95% CI above 0.
Usage: python scripts/step4a_question_search.py <dataset>    (pmdata lifesnaps ifh openmhc_hourly relax femstate hrv_diary finnish)
       python scripts/step4a_question_search.py select       (BH across all, picks winners)
       python scripts/step4a_question_search.py leakcheck    (shuffle test of each winner on half A)
       python scripts/step4a_question_search.py confirm      (winners that pass the leak test, on half B, once)
Amendment 2 (9 Dec, before half B was touched): the baseline's ingredients are model inputs; p-values from the bootstrap
spread; leak test; yes/no ratings (< 3 values: LifeSnaps feelings, diary wake-ups) are inputs only, not targets. Earlier runs kept in reports/results/step4a_v1_rulebug/ and step4a_v2_nobaselineinputs/.
Outputs: reports/results/step4a_search_<dataset>.csv, step4a_search_all.csv, step4a_winners.json, step4a_confirmed.csv
"""
import sys, json, time, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
ARG = sys.argv[1] if len(sys.argv) > 1 else "pmdata"
sys.argv = sys.argv[:1] + ["x"]
import step1c_correlation_map as S1
from bw.model.features import _past_pct

RES = ROOT / "reports" / "results"; DATA_OUT = ROOT / "data" / "interim"
SEED = 20261209; NBOOT = 300
# +1 = higher is worse, -1 = higher is better. Sources: bw/loaders.py comments (PMData mood/stress/fatigue/readiness higher = better;
# LifeSnaps negative vs positive lists; IFH PANAS), fem-state symptom severity, the HRV-diary columns, the Finnish EMA wording.
DIRECTION = {
    "badness": 1, "mood": 1, "lab_fatigue": -1, "lab_mood": -1, "lab_stress": -1, "lab_readiness": -1, "lab_sleep_quality": -1,
    "lab_sad": 1, "lab_tense_anxious": 1, "lab_tired": 1, "lab_happy": -1, "lab_rested_relaxed": -1, "lab_alert": -1,
    "lab_na": 1, "lab_upset": 1, "lab_nervous": 1, "lab_irritable": 1, "lab_pa": -1, "lab_attentive": -1, "lab_determined": -1,
    "headaches": 1, "cramps": 1, "sorebreasts": 1, "fatigue": 1, "sleepissue": 1, "moodswing": 1, "stress": 1, "foodcravings": 1,
    "indigestion": 1, "bloating": 1, "appetite": 1,
    "diary_sleep_latency": 1, "diary_waso": 1, "diary_wakeups_night": 1, "diary_sleep_efficiency": -1, "diary_sleep_duration": -1,
    "lab_happiness": -1, "lab_lonely": 1, "lab_negative": 1, "lab_connect": -1, "lab_positive": -1}
NIGHT = {"sleep_min", "sleep_eff", "sleep_onset_h", "temp_night", "hr_night", "rmssd_night", "hr_night_diary", "hrv", "resp_rate",
         "sleep_latency_min", "wakeups", "sleep_sd7", "onset_sd7", "onset_dev", "sleep_awake"}
EXTRA = ["resp_rate", "sleep_latency_min", "wakeups", "screen_unlocks", "screen_on_min", "dsl"]
HORIZONS = ["now", "+1", "+2", "+3", "any3"]
VARIANTS = {"badness": [(0.8, 28, 10), (0.7, 28, 10), (0.8, 14, 7)]}


def load(name):
    if name == "femstate":
        d, labels = S1.femstate()
        d = pd.concat([d, pd.get_dummies(d["phase"], prefix="phase", dtype=float)], axis=1)
    elif name == "hrv_diary":
        d, labels = S1.hrv_diary()
    elif name == "finnish":
        d = pd.read_parquet(DATA_OUT / "daily_finnish.parquet"); d["date"] = pd.to_datetime(d["date"]).dt.normalize()
        d = S1.derive(S1.complete_grid(d)); labels = ["lab_lonely", "lab_connect", "lab_positive", "lab_negative"]
    else:
        d, labels = S1.built(name)
    labels = [l for l in labels if l in DIRECTION and l in d and d[l].notna().sum() > 0]
    sig = [c for c in S1.SIGNALS + EXTRA if c in d and d[c].notna().sum() > 0 and c not in labels]
    sig += [c for c in d.columns if c.startswith("phase_")]
    return d.sort_values(["person_id", "date"]).reset_index(drop=True), labels, sig


def past_stats(s, w, minp):
    p = s.shift(1).rolling(w, min_periods=minp)
    return p.mean(), p.std(), p.quantile


def events(d, lab, q=0.8, w=28, minp=10):
    """her own hard event for one label (higher = worse after the turn) + rule percentile + past event rate"""
    out = []
    for pid, g in d.groupby("person_id", sort=False):
        x = DIRECTION[lab] * g[lab].astype(float)
        past = x.shift(1).rolling(w, min_periods=minp)
        thr, med = past.quantile(q), past.median()
        ev = ((x >= thr) & (x > med)).astype(float).where(x.notna() & thr.notna())
        # same baseline as every earlier result: share of her previous w rated days that were LOWER than today
        # (bw/model/features.py _past_pct; ties count as not lower). v1 of this script counted ties as lower,
        # which put her usual tied days at the top: fixed 9 Dec 2026, v1 results kept in reports/results/step4a_v1_rulebug/
        pct = pd.Series(_past_pct(x.astype(float).reset_index(drop=True), w=w, minp=min(7, minp)), index=g.index)
        rate = ev.shift(1).rolling(w, min_periods=minp).mean()
        out.append(pd.DataFrame({"ev": ev, "pct": pct, "rate": rate}, index=g.index))
    return pd.concat(out).reindex(d.index)


def zfeat(d, cols, prefix):
    F = {}
    g = d.groupby("person_id", sort=False)
    for c in cols:
        s = d[c].astype(float)
        m = g[c].transform(lambda v: v.shift(1).rolling(28, min_periods=7).mean())
        sd = g[c].transform(lambda v: v.shift(1).rolling(28, min_periods=7).std())
        z = (s - m) / sd.replace(0, np.nan)
        F[f"{prefix}{c}_z"] = z
        F[f"{prefix}{c}_z1"] = z.groupby(d.person_id).shift(1)
        F[f"{prefix}{c}_z3"] = z.groupby(d.person_id).transform(lambda v: v.rolling(3, min_periods=1).mean())
        F[f"{prefix}{c}_miss"] = s.isna().astype(float)
    return pd.DataFrame(F, index=d.index)


def target(ev, d, h):
    g = ev.groupby(d.person_id)
    if h == "now":
        return ev
    if h == "any3":
        nxt = pd.concat([g.shift(-k) for k in (1, 2, 3)], axis=1)
        return nxt.max(axis=1).where(nxt.notna().sum(axis=1) >= 2)
    return g.shift(-int(h[1]))


def rule_inputs(d, labels):
    """amendment 2: the baseline's own ingredients for every rating, as model inputs (as in the earlier project models:
    bad_pct, hard_today, hard_rate_past): today's percentile vs her previous 28 days, hard today, her past hard-day rate"""
    out = {}
    for lab in labels:
        E = events(d, lab)
        out[f"c_{lab}_pct"] = E.pct; out[f"c_{lab}_hard"] = E.ev; out[f"c_{lab}_rate"] = E.rate
    return pd.DataFrame(out, index=d.index)


def features(d, labels, sig, h, RI=None):
    """inputs known at the moment of the forecast. 'now' = evening of day t without day t's ratings."""
    W = zfeat(d, sig, "w_")
    C = zfeat(d, labels, "c_")
    if RI is not None:
        C = pd.concat([C, RI], axis=1)
    if h == "now":
        C = C.groupby(d.person_id).shift(1)                       # ratings only up to yesterday
        day_cols = [c for c in W.columns if not any(c.startswith(f"w_{n}_") for n in NIGHT)]
        W[day_cols] = W[day_cols].groupby(d.person_id).shift(1)   # daytime signals only up to yesterday
    for c in [c for c in d.columns if c.startswith("phase_")] + (["dsl"] if "dsl" in d else []):
        W["w_" + c] = d[c].astype(float)
    return {"watch": W, "checkin": C, "both": pd.concat([W, C], axis=1)}


def auc(y, p):
    y = np.asarray(y); p = np.asarray(p)
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan


def boot(df, cols, n=NBOOT, seed=0):
    """person bootstrap of pooled AUROC for each column in cols and of the gain of cols[0] over cols[1]"""
    rng = np.random.default_rng(seed); ids = df.person_id.unique(); grp = {k: v for k, v in df.groupby("person_id")}
    gains = []
    for _ in range(n):
        s = pd.concat([grp[i] for i in rng.choice(ids, len(ids))])
        a, b = auc(s.y, s[cols[0]]), auc(s.y, s[cols[1]])
        if np.isfinite(a) and np.isfinite(b):
            gains.append(a - b)
    g = np.array(gains)
    # amendment 2: one-sided p from the bootstrap spread (normal approximation); counting draws (v1, v2) could not go below
    # 1/301, too coarse for the BH correction across ~1,500 tests
    from scipy.stats import norm
    p = float(norm.sf(g.mean() / g.std())) if g.std() > 0 else (0.0 if g.mean() > 0 else 1.0)
    return float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5)), p


def per_person(df, col):
    v = [auc(g.y, g[col]) for _, g in df.groupby("person_id") if g.y.nunique() == 2 and len(g) >= 10]
    v = [x for x in v if np.isfinite(x)]
    return (float(np.median(v)) if v else np.nan), len(v)


def make_model(kind):
    if kind == "logistic":
        from sklearn.pipeline import make_pipeline
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    import lightgbm as lgb
    return lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=20, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1)


def oof(X, y, pid, kind):
    ids = np.array(sorted(set(pid))); rng = np.random.default_rng(SEED); rng.shuffle(ids)
    k = len(ids) if len(ids) < 10 else 5
    fold = {p: i % k for i, p in enumerate(ids)}; f = np.array([fold[p] for p in pid])
    pred = np.full(len(y), np.nan)
    for i in range(k):
        tr, te = f != i, f == i
        if len(np.unique(y[tr])) < 2:
            continue
        m = make_model(kind).fit(X[tr], y[tr]); pred[te] = m.predict_proba(X[te])[:, 1]
    return pred


def halves(d):
    ids = np.array(sorted(d.person_id.unique(), key=str)); rng = np.random.default_rng(SEED); rng.shuffle(ids)
    return set(ids[: len(ids) // 2]), set(ids[len(ids) // 2:])


def jobs(labels):
    for lab in labels:
        for v in VARIANTS.get(lab, [(0.8, 28, 10)]):
            for h in HORIZONS:
                yield lab, v, h


def search(name):
    out_f = RES / f"step4a_search_{name}.csv"
    done = pd.read_csv(out_f) if out_f.exists() else pd.DataFrame()
    key = lambda r: f"{r['label']}|{r['variant']}|{r['horizon']}|{r['inputs']}|{r['model']}"
    seen = set(done.apply(key, axis=1)) if len(done) else set()
    d, labels, sig = load(name); A, B = halves(d)
    RI = rule_inputs(d, labels)
    t0 = time.time(); rows = []; FSC = {}
    # amendment 2: yes/no ratings (fewer than 3 values) are inputs only, never targets: on a 0/1 scale "her worst 20%"
    # only exists while she mostly answered the other way, so a model can learn the rule itself (LifeSnaps 'happy': 0.94)
    targets = [l for l in labels if d[l].dropna().nunique() >= 3]
    for lab, v, h in jobs(targets):
        vname = f"q{int(v[0]*100)}_w{v[1]}"
        if all(f"{lab}|{vname}|{h}|{i}|{m}" in seen for i in ("watch", "checkin", "both") for m in ("logistic", "lightgbm")):
            continue
        E = events(d, lab, *v)
        y = target(E.ev, d, h)
        rule = (E.pct.groupby(d.person_id).shift(1) if h == "now" else E.pct).fillna(E.rate).fillna(1 - v[0])
        if h not in FSC:
            FSC[h] = features(d, labels, sig, h, RI)
        FS = FSC[h]
        base = pd.DataFrame({"person_id": d.person_id, "y": y, "rule": rule})
        mask = base.y.notna() & d.person_id.isin(A)
        a = base[mask]
        n_ok = int(a.groupby("person_id").y.nunique().eq(2).sum()); n_ev = int(a.y.sum())
        for inp, X in FS.items():
            X = X.replace([np.inf, -np.inf], np.nan)
            Xa = X[mask].to_numpy(dtype=float); ya = a.y.to_numpy().astype(int); pa = a.person_id.to_numpy()
            for kind in ("logistic", "lightgbm"):
                r = {"dataset": name, "label": lab, "variant": vname, "horizon": h, "inputs": inp, "model": kind,
                     "people_A": int(a.person_id.nunique()), "people_both_outcomes": n_ok, "events": n_ev, "rows": len(a)}
                if key(r) in seen:
                    continue
                if n_ok < 8 or n_ev < 50 or Xa.shape[1] == 0:
                    r["status"] = "not testable"; rows.append(r); continue
                p = oof(Xa, ya, pa, kind)
                df = a.assign(p=p).dropna(subset=["p"])
                r.update({"status": "ok", "auroc": auc(df.y, df.p), "auroc_rule": auc(df.y, df.rule)})
                r["gain"] = r["auroc"] - r["auroc_rule"]
                r["gain_ci_low"], r["gain_ci_high"], r["p_boot"] = boot(df, ["p", "rule"])
                r["per_person_median"], r["per_person_n"] = per_person(df, "p")
                r["per_person_median_rule"], _ = per_person(df, "rule")
                rows.append(r)
        pd.concat([done, pd.DataFrame(rows)], ignore_index=True).round(4).to_csv(out_f, index=False)
        print(f"[{time.time()-t0:5.0f}s] {name} {lab} {vname} {h}: {len(rows)} new rows", flush=True)
    print("done", name)


def select():
    A = pd.concat([pd.read_csv(f) for f in sorted(RES.glob("step4a_search_*.csv")) if f.stem != "step4a_search_all"], ignore_index=True)
    ok = A.status == "ok"; p = A.loc[ok, "p_boot"].to_numpy(); m = len(p); o = np.argsort(p)
    q = np.empty(m); q[o] = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    A.loc[ok, "q"] = np.minimum(q, 1).round(5)
    A["winner_A"] = ok & (A.auroc >= 0.60) & (A.gain_ci_low > 0) & (A.q < 0.05)
    A.to_csv(RES / "step4a_search_all.csv", index=False)
    W = A[A.winner_A].sort_values("gain", ascending=False)
    summary = {"tests_run": int(ok.sum()), "not_testable": int((~ok).sum()), "winners_on_A": int(len(W)),
               "by_dataset": A[ok].groupby("dataset").size().to_dict(),
               "winners": W[["dataset", "label", "variant", "horizon", "inputs", "model", "auroc", "auroc_rule", "gain",
                             "gain_ci_low", "q", "per_person_median", "per_person_median_rule"]].round(3).to_dict("records")}
    (RES / "step4a_winners.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ["tests_run", "not_testable", "winners_on_A", "by_dataset"]}, indent=1))


def leakcheck():
    """amendment 2: leak test for each winner on half A. Her outcome days are shuffled within each person (her base rate stays,
    the day-to-day link breaks); out-of-fold scores are recomputed. A real signal collapses: per-person median AUROC near 0.5.
    A winner fails if the shuffled per-person median AUROC is >= 0.60."""
    S = json.loads((RES / "step4a_winners.json").read_text()); W = S["winners"]; rng = np.random.default_rng(SEED)
    for name in sorted({w["dataset"] for w in W}):
        d, labels, sig = load(name); A, B = halves(d); RI = rule_inputs(d, labels); FSC = {}
        for w in [w for w in W if w["dataset"] == name]:
            v = next(x for x in VARIANTS.get(w["label"], [(0.8, 28, 10)]) if f"q{int(x[0]*100)}_w{x[1]}" == w["variant"])
            E = events(d, w["label"], *v); y = target(E.ev, d, w["horizon"])
            if w["horizon"] not in FSC:
                FSC[w["horizon"]] = features(d, labels, sig, w["horizon"], RI)
            X = FSC[w["horizon"]][w["inputs"]].replace([np.inf, -np.inf], np.nan)
            base = pd.DataFrame({"person_id": d.person_id, "y": y}); m = base.y.notna() & d.person_id.isin(A)
            a = base[m].copy()
            a["y"] = a.groupby("person_id").y.transform(lambda s: pd.Series(rng.permutation(s.to_numpy()), index=s.index))
            p = oof(X[m].to_numpy(float), a.y.to_numpy().astype(int), a.person_id.to_numpy(), w["model"])
            df = a.assign(p=p).dropna(subset=["p"])
            w["shuffled_auroc"] = round(auc(df.y, df.p), 3); w["shuffled_per_person_median"] = round(per_person(df, "p")[0], 3)
            w["passes_leak_test"] = bool(w["shuffled_per_person_median"] < 0.60)
            print(name, w["label"], w["horizon"], w["inputs"], w["model"], "shuffled:", w["shuffled_auroc"], w["shuffled_per_person_median"], flush=True)
    S["winners"] = W; S["winners_passing_leak_test"] = int(sum(w.get("passes_leak_test", False) for w in W))
    (RES / "step4a_winners.json").write_text(json.dumps(S, indent=1))
    print("passing leak test:", S["winners_passing_leak_test"], "of", len(W))


def confirm():
    W = [w for w in json.loads((RES / "step4a_winners.json").read_text())["winners"] if w.get("passes_leak_test")]
    rows = []
    for name in sorted({w["dataset"] for w in W}):
        d, labels, sig = load(name); A, B = halves(d)
        for w in [w for w in W if w["dataset"] == name]:
            v = next(x for x in VARIANTS.get(w["label"], [(0.8, 28, 10)]) if f"q{int(x[0]*100)}_w{x[1]}" == w["variant"])
            E = events(d, w["label"], *v); y = target(E.ev, d, w["horizon"])
            rule = (E.pct.groupby(d.person_id).shift(1) if w["horizon"] == "now" else E.pct).fillna(E.rate).fillna(1 - v[0])
            X = features(d, labels, sig, w["horizon"], rule_inputs(d, labels))[w["inputs"]].replace([np.inf, -np.inf], np.nan)
            base = pd.DataFrame({"person_id": d.person_id, "y": y, "rule": rule})
            ma = base.y.notna() & d.person_id.isin(A); mb = base.y.notna() & d.person_id.isin(B)
            m = make_model(w["model"]).fit(X[ma].to_numpy(float), base.y[ma].astype(int).to_numpy())
            b = base[mb].assign(p=m.predict_proba(X[mb].to_numpy(float))[:, 1])
            r = {**{k: w[k] for k in ["dataset", "label", "variant", "horizon", "inputs", "model"]},
                 "people_B": int(b.person_id.nunique()), "auroc_B": auc(b.y, b.p), "auroc_rule_B": auc(b.y, b.rule)}
            r["gain_B"] = r["auroc_B"] - r["auroc_rule_B"]
            r["gain_B_ci_low"], r["gain_B_ci_high"], _ = boot(b, ["p", "rule"], seed=1)
            r["per_person_median_B"], _ = per_person(b, "p")
            r["confirmed"] = bool(r["gain_B_ci_low"] > 0)
            rows.append(r); print(r, flush=True)
    pd.DataFrame(rows).round(4).to_csv(RES / "step4a_confirmed.csv", index=False)


if __name__ == "__main__":
    {"select": select, "leakcheck": leakcheck, "confirm": confirm}.get(ARG, lambda: search(ARG))()
