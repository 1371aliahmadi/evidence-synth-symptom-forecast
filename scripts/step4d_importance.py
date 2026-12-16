"""Step 4d (B3 in docs/OPEN_ITEMS.md): which inputs drive each winning model ("importance pictures").
Fixed before the run (10 Dec 2026); the winners and their settings are those of docs/STEP4B_RESULTS.md, nothing is re-chosen here.

Method: permutation importance BY INPUT GROUP. Shuffle the columns of one group together across the scored rows (so the
group's values come from other days / people), predict again with the SAME fitted model, and
    importance = AUROC(original rows) - AUROC(rows with that group shuffled),   mean over repeats.
A large drop = the model leans on that group. About 0 = the model does not need it (or another group carries the same
information). Never on bench people: synthetic = validation people; real = the held-out dataset of leave-one-dataset-out.
  Q1a tomorrow (real)        R_tabpfn_v3 (winner), fitted on the 5 other datasets exactly as scripts/step4b_gpu.py
  Q1b next 3 days (real)     H_stack = mean rank of R_tabpfn_v3, R_tabiclv2, R_autogluon, R_lightgbm (each refit as in step4b_gpu.py)
  Q2 illness (synth v1.7)    gru|sequence, refit as in step4b_gpu.py; a channel group is shuffled across windows (values + missing flags)
  Q4 PMDD hint (synth v1.7)  hyb_stack = mean rank of tabpfn_v3, tabiclv2, lightgbm, logistic; groups AND single inputs, 20 repeats
  Q3 cycle pattern           logistic (winner): weights per 1 SD of each input (no shuffling needed)
  Q12 self-check             only 2 inputs; already answered by phase 15b (ASRS alone vs ASRS + WURS): not rerun here
Speed: each model predicts the original rows and all shuffled copies in ONE call (copies stacked), so it is fitted once per dataset.
  The original copy is compared with step 4b's cached predictions (reproducibility, reported, not asserted: AutoGluon and the GRU
  are refit, so small differences are expected).
Sizes: real = at most 3,000 random held-out rows per dataset (seed 7), 2 repeats; Q2 = at most 10,000 validation windows, 2 repeats.

Usage (from brain_weather/, conda env bw2, GPU):   python scripts/step4d_importance.py all
  parts: real | q2 | q4 | q3 | figure.   Options: --debug (every 10th person, small sizes, *_debug files), --fake (stand-in models,
  code test only, *_debug files), --redo (ignore finished parts). Finished parts are kept in the JSON, so a stopped run resumes.
Output: reports/results/step4d_importance.json, reports/figures/step4d_importance.png (aggregates only)
"""
import sys, json, time, argparse, warnings, importlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np, pandas as pd
import lightgbm as lgb
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from bw.model import fm_models as FM
warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("what", choices=["all", "real", "q2", "q4", "q3", "figure"])
ap.add_argument("--debug", action="store_true"); ap.add_argument("--fake", action="store_true"); ap.add_argument("--redo", action="store_true")
A = ap.parse_args()
DBG = "_debug" if (A.debug or A.fake) else ""
SMALL = A.debug or A.fake
MODE = "v1_7_fixed"
NAMES = ["pmdata", "lifesnaps", "ifh", "openmhc_hourly", "femstate", "relax"]
RES = ROOT / "reports" / "results"; FIG = ROOT / "reports" / "figures"; GCACHE = ROOT / "data" / "interim" / "step4b_gpu"
GCACHE.mkdir(parents=True, exist_ok=True)
OUT_F = RES / f"step4d_importance{DBG}.json"
FM.configure(fake=A.fake, tmp=GCACHE)
t0 = time.time(); log = lambda *x: print(f"[{time.time()-t0:6.0f}s]", *x, flush=True)
OUT = json.loads(OUT_F.read_text()) if (OUT_F.exists() and not A.redo) else {}
OUT.update({"_note": "Permutation importance by input group (AUROC lost when the group is shuffled); see the script's docstring.",
            "_fake_models": A.fake, "_debug": bool(A.debug)})
save = lambda: OUT_F.write_text(json.dumps(OUT, indent=1, default=float))

# ------------------------------------------------------------------ input groups (every input in exactly one group; checked)
REAL_GROUPS = {   # transfer + cycle features (bw/model/transfer.py COLS)
    "Check-in answers (today, past days)": ["bad_z", "bad_pct", "hard_today", "bad_z_lag1", "bad_z_lag2", "bad_z_mean3", "bad_z_mean7", "hard_rate_past"],
    "Check-in habit": ["checked_today", "checkin_rate28", "days_since_checkin"],
    "Watch worn": ["worn"],
    "Heart (resting HR, HRV)": ["rhr_z", "rhr_z_lag1", "rhr_z_mean3", "hrv_sdnn_z", "hrv_sdnn_z_lag1"],
    "Sleep": ["sleep_min_z", "sleep_min_z_lag1", "sleep_onset_h_z", "sleep_eff_z"],
    "Steps": ["steps_z", "steps_z_lag1"],
    "Wrist temperature": ["wrist_temp_delta_z"],
    "Weekday": ["tom_dow_sin", "tom_dow_cos", "tom_weekend"],
    "Cycle (day of cycle, window)": ["cyc_since", "cyc_to_next", "cyc_len_est", "tom_period_1_3", "tom_days_4_8", "tom_week_before",
                                     "tom_rest", "tom_window_profile_z"],
}
SEQ_SYN = ["bad_z", "hard_today", "checked_today", "mood_z", "calm_z", "energy_z", "focus_z", "task_start_z", "overwhelm_z",
           "restless_impulsive_z", "sensory_overload_z", "pain", "caffeine", "med_taken", "rhr_z", "hrv_sdnn_z", "sleep_min_z",
           "sleep_onset_h_z", "sleep_eff_z", "steps_z", "active_min_z", "wrist_temp_delta_z", "sleep_latency_min_z", "wakeups_z",
           "resp_rate_z", "walking_hr_z", "stand_time_z", "noise_dba_z", "reminder_log_z", "worn", "tom_period_1_3", "tom_days_4_8",
           "tom_week_before", "tom_dow_sin", "tom_dow_cos", "tom_weekend"]          # = scripts/step4b_gpu.py SEQ_SYN (checked below)
SEQ_GROUPS = {
    "Check-in answers": ["bad_z", "hard_today", "mood_z", "calm_z", "energy_z", "focus_z", "task_start_z", "overwhelm_z",
                         "restless_impulsive_z", "sensory_overload_z"],
    "Check-in habit": ["checked_today"],
    "Pain, caffeine, medication": ["pain", "caffeine", "med_taken"],
    "Heart and breathing": ["rhr_z", "hrv_sdnn_z", "walking_hr_z", "resp_rate_z"],
    "Sleep": ["sleep_min_z", "sleep_onset_h_z", "sleep_eff_z", "sleep_latency_min_z", "wakeups_z"],
    "Movement": ["steps_z", "active_min_z", "stand_time_z"],
    "Wrist temperature": ["wrist_temp_delta_z"],
    "Noise, reminders": ["noise_dba_z", "reminder_log_z"],
    "Watch worn": ["worn"],
    "Cycle window, weekday": ["tom_period_1_3", "tom_days_4_8", "tom_week_before", "tom_dow_sin", "tom_dow_cos", "tom_weekend"],
}
W_GROUPS = {   # Q3 / Q4 woman profile (scripts/step4b_cycle_pmdd.py WCOLS)
    "Cycle profile (how hard each window is)": ["z_period_1_3", "z_days_4_8", "z_week_before", "z_rest", "z_range"],
    "Same window every cycle": ["wb_consistency", "period_consistency"],
    "App's pattern test": ["pat_available", "pat_found", "pat_p", "pat_diff"],
    "Amount of data": ["n_cycles", "n_rated"],
    "ADHD, medication, questionnaires": ["adhd", "medicated", "asrs18_total", "wurs_total"],
}


def check_groups(groups, cols, what):
    flat = [c for g in groups.values() for c in g]
    assert sorted(flat) == sorted(cols), f"{what}: groups do not cover the inputs exactly: missing {set(cols) - set(flat)}, extra {set(flat) - set(cols)}"


def auc(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float); ok = ~np.isnan(y) & ~np.isnan(p)
    return float(roc_auc_score(y[ok], p[ok])) if ok.sum() > 10 and len(set(y[ok])) == 2 else float("nan")


def import_with_argv(mod, argv):
    old = sys.argv; sys.argv = [old[0]] + argv
    try:
        return importlib.import_module(mod)
    finally:
        sys.argv = old


def shuffled_copies(X, groups, repeats, seed0):
    """original + one copy per (group, repeat) with that group's columns shuffled together across rows; returns big frame + keys"""
    copies, keys = [X], [("original", -1)]
    for gi, (g, cols) in enumerate(groups.items()):
        for r in range(repeats):
            perm = np.random.default_rng(seed0 + 1000 * r + gi).permutation(len(X))
            Xp = X.copy(); Xp[cols] = X[cols].to_numpy()[perm]; copies.append(Xp); keys.append((g, r))
    return pd.concat(copies, ignore_index=True), keys


def drops(y, P, keys):
    """P: (copies, rows) predictions; returns AUROC of the original and {group: [drop per repeat]}"""
    a0 = auc(y, P[0]); d = {}
    for (g, r), p in zip(keys[1:], P[1:]):
        d.setdefault(g, []).append(a0 - auc(y, p))
    return a0, d


def repro(p_new, p_old):
    ok = ~np.isnan(p_old)
    return {"max_abs_diff": float(np.max(np.abs(p_new[ok] - p_old[ok]))), "spearman": float(spearmanr(p_new[ok], p_old[ok])[0])}


# ------------------------------------------------------------------ Q1a / Q1b, real data, leave one dataset out
def stage_real():
    SR = importlib.import_module("step4b_real"); FEATS = SR.FEATS
    check_groups(REAL_GROUPS, FEATS, "real")
    n_max, reps = (500, 1) if SMALL else (3000, 2)
    OUT.setdefault("real", {})
    for name in NAMES:
        if not A.redo and all(name in OUT["real"].get(t, {}) for t in ("t1", "any3")):
            log("real", name, "already done"); continue
        E0 = SR.load(name)
        O0 = pd.concat([SR.load(o).assign(person_id=lambda d, o=o: o + ":" + d.person_id.astype(str)) for o in NAMES if o != name], ignore_index=True)
        for task, members in (("t1", ["R_tabpfn_v3"]), ("any3", ["R_tabpfn_v3", "R_tabiclv2", "R_autogluon", "R_lightgbm"])):
            yc = f"y_{task}"
            E = E0[E0[yc].notna()].reset_index(drop=True).assign(y=lambda d: d[yc].astype(int)); n = len(E)
            O = O0[O0[yc].notna()]; X, y = O[FEATS], O[yc].astype(int)
            idx = np.sort(np.random.default_rng(7).choice(n, min(n, n_max), replace=False))
            Xs = E.iloc[idx][FEATS].reset_index(drop=True); ys = E.y.to_numpy()[idx]
            big, keys = shuffled_copies(Xs, REAL_GROUPS, reps, seed0=11)
            fits = {"R_tabpfn_v3": lambda: FM.tabpfn_v3(*(lambda D: (D[FEATS], D[yc]))(FM.cap_people(O, 10000)), big),
                    "R_tabiclv2": lambda: FM.tabiclv2(*(lambda D: (D[FEATS], D[yc]))(FM.cap_people(O, 20000)), big),
                    "R_autogluon": lambda: FM.autogluon(X, y, big, groups=O.person_id.to_numpy()),
                    "R_lightgbm": lambda: SR.m_lgb(X, y).predict(big)}
            cache = GCACHE / f"P_real_{name}_{task}.parquet"; old = pd.read_parquet(cache) if cache.exists() else None
            P, rep = {}, {}
            for m in members:
                t1 = time.time(); P[m] = np.asarray(fits[m](), float).reshape(len(keys), len(Xs))
                if old is not None and m in old.columns and not A.fake and not A.debug:
                    rep[m] = repro(P[m][0], old[m].to_numpy()[idx])
                log("real", name, task, m, f"{time.time()-t1:.0f}s", "repro", rep.get(m))
            S = P[members[0]] if len(members) == 1 else np.stack([FM.mean_rank(*[P[m][c] for m in members]) for c in range(len(keys))])
            a0, d = drops(ys, S, keys)
            OUT["real"].setdefault(task, {})[name] = {"model": "R_tabpfn_v3" if task == "t1" else "H_stack", "rows_scored": len(Xs),
                                                       "positives": int(ys.sum()), "repeats": reps, "auroc_original": a0, "drop": d, "repro_vs_step4b": rep}
            log("real", name, task, "AUROC", round(a0, 3), {g: round(float(np.mean(v)), 4) for g, v in d.items()})
            save()


# ------------------------------------------------------------------ Q2 illness, GRU, synthetic v1.7 (validation people)
def load_synth(SM):
    src = ROOT / "data" / "synthetic" / MODE
    F = pd.read_parquet(src / "features_4b.parquet")
    F = F.merge(pd.read_parquet(src / "persons.parquet")[["person_id", "sex", "cycle_status"]], on="person_id", how="left").reset_index(drop=True)
    assert (F.person_id != F.person_id.shift()).sum() == F.person_id.nunique(), "people not contiguous"
    F["split"] = F.person_id.map(SM.split)
    if SMALL:
        F = F[F.person_id.str[1:].astype(int) % 10 == 0].reset_index(drop=True)
    return F


def fake_gru(Wtr, ytr, X_pred):
    """--fake only: logistic on the last day of each window (stands in for the GRU; torch not needed)"""
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(max_iter=500).fit(Wtr[:, -1, :], ytr)
    return [m.predict_proba(x[:, -1, :])[:, 1] for x in X_pred], [{"fake": True}]


def stage_q2():
    if "q2" in OUT and not A.redo:
        log("q2 already done"); return
    gpu_src = (ROOT / "scripts" / "step4b_gpu.py").read_text()
    assert all(f'"{c}"' in gpu_src for c in SEQ_SYN), "SEQ_SYN differs from scripts/step4b_gpu.py"
    check_groups(SEQ_GROUPS, SEQ_SYN, "Q2")
    SM = import_with_argv("step4b_synth_models", [MODE]); F = load_synth(SM)
    ycol = SM.TASKS["illness"][0]; lab = F[ycol].notna().to_numpy()
    D = F[lab].copy(); D["y"] = D[ycol].astype(int)
    tr, va = D[D.split == "train"], D[D.split == "val"]
    trw = FM.cap_people(tr[tr.day >= 29], 150000)                              # as step4b_gpu.py gru_fn
    k_tr = F.index.isin(trw.index)
    Wtr = FM.windows(F, SEQ_SYN, k_tr); ytr_w = D.loc[F.index[k_tr], "y"].to_numpy(); g_tr = F.person_id.to_numpy()[k_tr]
    n_max, reps = (1500, 1) if SMALL else (10000, 2)
    idx = np.sort(np.random.default_rng(7).choice(len(va), min(len(va), n_max), replace=False))
    k_va = F.index.isin(va.index[idx]); Wva = FM.windows(F, SEQ_SYN, k_va); yv = va.y.to_numpy()[idx]
    C = len(SEQ_SYN); Xp, keys = [Wva], [("original", -1)]
    for gi, (g, cols) in enumerate(SEQ_GROUPS.items()):
        ch = [SEQ_SYN.index(c) for c in cols]; ch = ch + [C + j for j in ch]          # value channels + their missing flags
        for r in range(reps):
            perm = np.random.default_rng(11 + 1000 * r + gi).permutation(len(Wva))
            W = Wva.copy(); W[:, :, ch] = Wva[perm][:, :, ch]; Xp.append(W); keys.append((g, r))
    log("q2 windows: train", len(Wtr), "scored", len(Wva), "x", len(Xp), "copies; illness days among scored", int(yv.sum()))
    if A.fake:
        outs, info = fake_gru(Wtr, ytr_w, Xp)
    else:
        outs, info = FM.gru(Wtr, ytr_w, g_tr, Xp)                                  # same call and settings as step4b_gpu.py
    P = np.stack(outs); a0, d = drops(yv, P, keys)
    rep = {}
    cache = GCACHE / f"P_synth_{MODE}_illness.parquet"
    if cache.exists() and not SMALL:
        old = pd.read_parquet(cache)
        if "gru|sequence" in old.columns:
            rep = repro(P[0], old["gru|sequence"].to_numpy()[:len(va)][idx])
    OUT["q2"] = {"model": "gru|sequence", "data": f"synthetic {MODE}, validation people", "windows_scored": len(Wva), "positives": int(yv.sum()),
                 "repeats": reps, "auroc_original": a0, "drop": d, "repro_vs_step4b": rep, "gru_info": info}
    log("q2 AUROC", round(a0, 3), {g: round(float(np.mean(v)), 4) for g, v in d.items()}, "repro", rep); save()


# ------------------------------------------------------------------ Q3 / Q4, woman profile, synthetic v1.7 (validation women)
def load_women():
    CPM = importlib.import_module("step4b_cycle_pmdd")
    from bw.model.features import woman_features
    src = ROOT / "data" / "synthetic" / MODE
    P = pd.read_parquet(src / "persons.parquet"); D = pd.read_parquet(src / "daily.parquet")
    P = P[P.sex == "female"]; D = D[D.person_id.isin(P.person_id)]
    PR = pd.read_parquet(src / "pattern_results_4b.parquet")
    W = woman_features(P, D, PR).merge(P[["person_id", "cyclical_responder", "responder_window", "pmdd"]], on="person_id")
    W = W[W.natural == 1]; n = W.person_id.str[1:].astype(int)
    if SMALL:
        W = W[n % 3 == 0]; n = W.person_id.str[1:].astype(int)
    grp = lambda d: d.person_id.str[1:].astype(int)
    return CPM, W[n <= 1400], W[(n > 1400) & (n <= 1700)], grp


def stage_q4():
    if "q4" in OUT and not A.redo:
        log("q4 already done"); return
    CPM, tr, va, grp = load_women(); Xc = CPM.WCOLS
    check_groups(W_GROUPS, Xc, "Q4")
    reps = 3 if SMALL else 20
    singles = {c: [c] for c in Xc}
    big_g, keys_g = shuffled_copies(va[Xc].reset_index(drop=True), W_GROUPS, reps, seed0=11)
    big_s, keys_s = shuffled_copies(va[Xc].reset_index(drop=True), singles, reps, seed0=5011)
    big = pd.concat([big_g, big_s.iloc[len(va):]], ignore_index=True); keys = keys_g + keys_s[1:]
    nv = len(va); P = {}
    P["lightgbm"] = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=7, min_child_samples=20, random_state=7,
                                       verbose=-1).fit(tr[Xc], tr.pmdd).predict_proba(big)[:, 1]          # as step4b_gpu.py synth_q4
    P["logistic"] = CPM.m_log(CPM.tune_C(tr[Xc], tr.pmdd, grp(tr))).fit(tr[Xc], tr.pmdd).predict_proba(big)[:, 1]
    P["tabpfn_v3"] = FM.tabpfn_v3(tr[Xc], tr.pmdd, big); P["tabiclv2"] = FM.tabiclv2(tr[Xc], tr.pmdd, big)
    P = {k: np.asarray(v, float).reshape(len(keys), nv) for k, v in P.items()}
    S = np.stack([FM.mean_rank(*[P[k][c] for k in ("tabpfn_v3", "tabiclv2", "lightgbm", "logistic")]) for c in range(len(keys))])
    yv = va.pmdd.to_numpy(); a0, d = drops(yv, S, keys)
    rep = {}
    cache = GCACHE / f"P_synth_{MODE}_q4.parquet"
    if cache.exists() and not SMALL:
        old = pd.read_parquet(cache)
        rep = {k: repro(P[k][0], old[k].to_numpy()[:nv]) for k in P if k in old.columns}
    OUT["q4"] = {"model": "hyb_stack", "data": f"synthetic {MODE}, validation women", "women_scored": nv, "positives": int(yv.sum()),
                 "repeats": reps, "auroc_original": a0, "drop_groups": {g: d[g] for g in W_GROUPS},
                 "drop_single_inputs": {c: d[c] for c in Xc}, "repro_vs_step4b": rep}
    log("q4 AUROC", round(a0, 3), {g: round(float(np.mean(d[g])), 4) for g in W_GROUPS}, "repro", rep); save()


def stage_q3():
    if "q3" in OUT and not A.redo:
        log("q3 already done"); return
    CPM, tr, va, grp = load_women(); Xc = CPM.WCOLS
    X, y = tr[Xc], tr.cyclical_responder
    Cbest = CPM.tune_C(X, y, grp(tr)); m = CPM.m_log(Cbest).fit(X, y)                 # as step4b_cycle_pmdd.py
    names = list(m[0].get_feature_names_out(Xc)); w = m[-1].coef_[0]
    ref = json.loads((RES / f"step4b_cycle_pmdd_{MODE}.json").read_text())["q3"]["model_logistic"]["C"]
    OUT["q3"] = {"model": "logistic", "data": f"synthetic {MODE}, training women", "C": Cbest, "C_in_step4b": ref,
                 "weights_per_1sd": dict(sorted(zip(names, map(float, w)), key=lambda t: -abs(t[1])))}
    log("q3 C", Cbest, "(step 4b:", ref, ")", list(OUT["q3"]["weights_per_1sd"].items())[:5]); save()


# ------------------------------------------------------------------ figure (aggregates only)
LABEL = {"t1": "Q1a hard day tomorrow (real data, TabPFN v3)", "any3": "Q1b hard day in the next 3 days (real data, stack)",
         "q2": "Q2 getting ill (synthetic v1.7, GRU)", "q4": "Q4 PMDD hint (synthetic v1.7, stack)"}


NICE = {"z_period_1_3": "Harder in period days 1-3", "z_days_4_8": "Harder on days 4-8", "z_week_before": "Harder in week before period",
        "z_rest": "Rest of cycle level", "z_range": "Spread between windows", "wb_consistency": "Week before: same every cycle",
        "period_consistency": "Period days: same every cycle", "pat_available": "Pattern test possible", "pat_found": "Pattern test: found",
        "pat_p": "Pattern test: p-value", "pat_diff": "Pattern test: difference", "n_cycles": "Cycles logged", "n_rated": "Days rated",
        "adhd": "ADHD", "medicated": "On ADHD medication", "asrs18_total": "ASRS score", "wurs_total": "WURS score"}
nice = lambda c: NICE.get(c[len("missingindicator_"):], c) + " (missing)" if c.startswith("missingindicator_") else NICE.get(c, c)


def figure():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 8,
                         "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                         "savefig.dpi": 300, "savefig.bbox": "tight", "pdf.fonttype": 42})
    BAR, DOT, TOP = "#9db4d6", "#333333", "#2b5c9e"
    fig, axs = plt.subplots(3, 2, figsize=(7.2, 9.4)); axs = axs.ravel()

    def panel(ax, letter, title, rows, xlabel, points=None):
        rows = sorted(rows, key=lambda t: t[1]); labs = [r[0] for r in rows]; m = np.array([r[1] for r in rows]); yy = np.arange(len(rows))
        cols = [TOP if i == len(rows) - 1 else BAR for i in range(len(rows))]
        ax.barh(yy, m, color=cols, height=0.65, zorder=1)
        if points is not None:
            for i, l in enumerate(labs):
                pts = np.asarray(points[l], float)
                ax.scatter(pts, np.full(len(pts), yy[i]) + np.random.default_rng(i).uniform(-0.18, 0.18, len(pts)), s=7, color=DOT, zorder=2, lw=0)
        ax.axvline(0, color="#777777", lw=0.6, zorder=0); ax.set_yticks(yy); ax.set_yticklabels(labs); ax.set_xlabel(xlabel); ax.margins(x=0.06)
        ax.set_title(title); ax.text(-0.02, 1.06, letter, transform=ax.transAxes, fontweight="bold", fontsize=10, ha="right", va="bottom")
        return labs[-1]

    xl = "AUROC lost when shuffled"
    for i, t in enumerate(("t1", "any3")):
        R = OUT.get("real", {}).get(t, {})
        if not R:
            axs[i].set_axis_off(); continue
        per = {g: [float(np.mean(R[n]["drop"][g])) for n in R] for g in REAL_GROUPS}
        top = panel(axs[i], "ab"[i], "", [(g, float(np.mean(v))) for g, v in per.items()], xl + f" (dots: {len(R)} held-out datasets)", per)
        axs[i].set_title(f"{LABEL[t]}\nleans most on: {top}")
    for ax, letter, key, gkey in ((axs[2], "c", "q2", "drop"), (axs[3], "d", "q4", "drop_groups")):
        Q = OUT.get(key)
        if not Q:
            ax.set_axis_off(); continue
        rows = [(g, float(np.mean(v))) for g, v in Q[gkey].items()]
        top = panel(ax, letter, "", rows, xl + f" (dots: {Q['repeats']} shuffles)", {g: v for g, v in Q[gkey].items()})
        ax.set_title(f"{LABEL[key]}\nleans most on: {top}")
    Q = OUT.get("q4")
    if Q:
        s = sorted(((c, float(np.mean(v))) for c, v in Q["drop_single_inputs"].items()), key=lambda t: -t[1])[:8]
        top = panel(axs[4], "e", "", [(nice(c), v) for c, v in s], xl + f" (dots: {Q['repeats']} shuffles)", {nice(c): Q["drop_single_inputs"][c] for c, _ in s})
        axs[4].set_title(f"Q4 single inputs, top 8\nleans most on: {top}")
    else:
        axs[4].set_axis_off()
    Q = OUT.get("q3")
    if Q:
        w = sorted(Q["weights_per_1sd"].items(), key=lambda t: -abs(t[1]))[:8]
        rows = sorted(w, key=lambda t: abs(t[1])); yy = np.arange(len(rows)); v = np.array([r[1] for r in rows])
        axs[5].barh(yy, v, color=[TOP if x > 0 else "#c9a26b" for x in v], height=0.65); axs[5].axvline(0, color="#777777", lw=0.6)
        axs[5].set_yticks(yy); axs[5].set_yticklabels([nice(r[0]) for r in rows]); axs[5].margins(x=0.06)
        axs[5].set_xlabel("Logistic weight per 1 SD\n(blue: more likely to have a cycle pattern)")
        axs[5].set_title(f"Q3 cycle pattern (synthetic v1.7, logistic)\nlargest weight: {nice(rows[-1][0])}")
        axs[5].text(-0.02, 1.06, "f", transform=axs[5].transAxes, fontweight="bold", fontsize=10, ha="right", va="bottom")
    else:
        axs[5].set_axis_off()
    fig.tight_layout(h_pad=1.6, w_pad=1.2)
    f = FIG / f"step4d_importance{DBG}.png"; fig.savefig(f); log("figure", f.name)


if __name__ == "__main__":
    log("device", FM.CFG["device"], "FAKE STAND-IN MODELS (code test only)" if A.fake else "", "DEBUG sizes" if A.debug else "")
    steps = {"real": stage_real, "q2": stage_q2, "q4": stage_q4, "q3": stage_q3, "figure": figure}
    for s in (["q3", "q4", "q2", "real", "figure"] if A.what == "all" else [A.what]):
        steps[s]()
    log("done", OUT_F.name)
