"""Phase 18: does the forecast get better by itself, and can a verifier tell? + what if she checks in less often?

Same data, labels and walk-forward blocks as phase 14 (cuts at 40/55/70/85/100% of each person's timeline; target =
harder day tomorrow, rolling labels). Model inputs: C (check-in only) and WC (watch + check-in), as in phase 14.

A. Learning loop (replay of the app over time)
   static        shared model trained once on the first 40% of everyone's timeline, never updated
   retrained     shared model retrained at every cut on all past data (= phase 14; learns from more people-time)
   +recal        retrained + her own recalibration, updated every day from her own past predictions and outcomes
                 (logistic on the model's logit: a + b*logit(p), penalised toward a=0, b=1 with k=10 pseudo-days;
                 needs 10+ past days with both outcomes)
   +bias         retrained + her own intercept only (b fixed at 1), updated every day
   Metrics per block (block 1 = days 40-55% of her timeline ... block 4 = 85-100%): Brier skill vs her own rate (as in
   phase 14), median per-person Brier skill, per-person AUROC over all test days.
   Verifier: at the start of blocks 2, 3, 4 each challenger is compared with 'static' on the PREVIOUS block only
   (paired per-person Brier difference, 95% bootstrap interval over people); promoted if the whole interval is below
   -1% of the champion's Brier score (a margin; the result without the margin is also saved).
   Audit: is the promoted challenger also better on the NEXT block (data the verifier never saw)?
   Placebo: 100 challengers that are NOT better by construction (static model refitted on a bootstrap resample of
   the same training data) -> share wrongly promoted = the verifier's false-promotion rate.
B. Fewer check-ins (active-learning question): the check-in features are rebuilt as if she had answered only on
   some days; tomorrow's label is kept from the full data (offline 'oracle' evaluation).
   full 100% | random 50% (about 3-4 days a week) | random 30% (about 2 days a week) (random: 5 draws each) |
   smart: ask when her watch changed (mean |z| of her watch signals above her own median of the previous 28 days;
   ask too when the watch is missing).
Usage: python scripts/phase18_learning_loop.py <pmdata|lifesnaps|openmhc_hourly|ifh> <A|B>
Only aggregates are written (reports/results/phase18_*.csv).
"""
import sys, warnings
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from bw.config import RES, RANDOM_SEED
import phase14_ablation as P14
from phase4d_v14 import prepare

warnings.filterwarnings("ignore")
CUTS = P14.CUTS
Y = "next_hard_roll"
K_RECAL, MIN_RECAL = 10.0, 10
VERIFY_MARGIN = 0.01


def load(name):
    d, wfeat, betw, miss = prepare(name)
    W = wfeat + [b for b in betw if b != "badness_pmean"] + [m for m in miss if m != "days_since_checkin"] + ["dow"]
    C = ["checkin_z", "hard_today", "badness_pmean", "days_since_checkin", "dow"]
    d["hard_today"] = d["hard_roll"]
    zc = [c for c in wfeat if c.endswith("_z")]
    return d, W, C, zc


def add_pos(u):
    u = u.copy()
    u["pos"] = u.groupby("person_id").cumcount() / u.groupby("person_id")[Y].transform("count")
    u["block"] = np.searchsorted(CUTS, u["pos"].values, side="right") - 1        # -1 = training part only
    return u


def zfit(tr, f):
    mu = tr[f].astype(float).mean(); sd = tr[f].astype(float).std().replace(0, 1).fillna(1)
    return lambda x: ((x[f].astype(float) - mu) / sd).fillna(0.0).values


def lr(X, y):
    return LogisticRegression(C=0.3, max_iter=3000).fit(X, y)


# ------------------------------------------------------------------------------------------------ A
def recal_online(te, col, slope=True):
    """Prequential per-person recalibration of p (day t uses only her days < t)."""
    out = np.full(len(te), np.nan); te = te.reset_index(drop=True)
    for pid, v in te.groupby("person_id", sort=False):
        idx = v.index.values; p = np.clip(v[col].values, 1e-4, 1 - 1e-4); x = np.log(p / (1 - p)); y = v[Y].values
        for j, i in enumerate(idx):
            a, b = 0.0, 1.0
            if j >= MIN_RECAL and 0 < y[:j].sum() < j:
                xs, ys = x[:j], y[:j]
                for _ in range(15):                                  # Newton steps, penalty k/2*(a^2+(b-1)^2)
                    q = 1 / (1 + np.exp(-(a + b * xs))); r = q - ys; w = q * (1 - q)
                    if slope:
                        g = np.array([r.sum() + K_RECAL * a, (r * xs).sum() + K_RECAL * (b - 1)])
                        H = np.array([[w.sum() + K_RECAL, (w * xs).sum()], [(w * xs).sum(), (w * xs * xs).sum() + K_RECAL]])
                        step = np.linalg.solve(H, g); a -= step[0]; b -= step[1]
                    else:
                        a -= (r.sum() + K_RECAL * a) / (w.sum() + K_RECAL)
            out[i] = 1 / (1 + np.exp(-(a + b * x[j])))
    return out


def brier_by_person(te, col):
    return te.groupby("person_id").apply(lambda v: ((v[col] - v[Y]) ** 2).mean())


def boot_ci_median(x, seed=RANDOM_SEED, n=2000):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 5:
        return [np.nan, np.nan]
    rng = np.random.default_rng(seed); m = np.median(rng.choice(x, (n, len(x))), axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def run_A(name, feats_name, feats, u):
    tr0 = u[u.block < 0]; Z0 = zfit(tr0, feats); m0 = lr(Z0(tr0), tr0[Y])
    te = u[u.block >= 0].copy()
    te["p_static"] = m0.predict_proba(Z0(te))[:, 1]
    te["p_retrained"] = np.nan; te["p_ref"] = np.nan
    for k in range(4):
        tr = u[u.pos < CUTS[k]]; m = te.block == k
        Z = zfit(tr, feats); te.loc[m, "p_retrained"] = lr(Z(tr), tr[Y]).predict_proba(Z(te[m]))[:, 1]
        gm = tr[Y].mean(); st = tr.groupby("person_id")[Y].agg(["sum", "count"])
        te.loc[m, "p_ref"] = te.loc[m, "person_id"].map((st["sum"] + 20 * gm) / (st["count"] + 20)).fillna(gm).values
    te = te.sort_values(["person_id", "pos"]).reset_index(drop=True)
    te["p_recal"] = recal_online(te, "p_retrained", True)
    te["p_bias"] = recal_online(te, "p_retrained", False)
    models = ["static", "retrained", "recal", "bias"]
    rows = []
    for k in range(4):
        b = te[te.block == k]
        for mo in models:
            bs = 1 - ((b[f"p_{mo}"] - b[Y]) ** 2).sum() / ((b.p_ref - b[Y]) ** 2).sum()
            pp = 1 - brier_by_person(b, f"p_{mo}") / brier_by_person(b, "p_ref")
            rows.append({"dataset": name, "inputs": feats_name, "block": k + 1, "model": mo, "days": len(b),
                         "people": b.person_id.nunique(), "brier_skill": round(float(bs), 4),
                         "pp_brier_skill_median": round(float(pp.median()), 4)})
    for mo in models:
        a = te.groupby("person_id").apply(lambda v: roc_auc_score(v[Y], v[f"p_{mo}"]) if v[Y].nunique() == 2 and len(v) >= 10 else np.nan).dropna()
        rows.append({"dataset": name, "inputs": feats_name, "block": "all", "model": mo, "days": len(te),
                     "people": int(len(a)), "pp_auroc_median": round(float(a.median()), 3), "auroc_ci95": [round(c, 3) for c in boot_ci_median(a)]})
    # verifier
    ver = []
    def decide(bprev, chal, champ="static"):
        """returns (promoted with margin, median diff, CI, promoted without margin). Margin: the interval must be below
        -1% of the champion's Brier score (= at least 0.01 more Brier skill), so tiny gains that a large group makes
        'significant' do not count (without it, 46% of placebo challengers were promoted on OpenMHC, 159 people)."""
        bc = brier_by_person(bprev, f"p_{champ}")
        dif = (brier_by_person(bprev, f"p_{chal}") - bc).dropna()
        lo, hi = boot_ci_median(dif)
        return hi < -VERIFY_MARGIN * float(bc.mean()), float(dif.median()), [lo, hi], hi < 0
    for k in range(1, 4):
        bprev, bnext = te[te.block == k - 1], te[te.block == k]
        for chal in ["retrained", "recal", "bias"]:
            prom, md, ci, prom0 = decide(bprev, chal)
            fut = (brier_by_person(bnext, f"p_{chal}") - brier_by_person(bnext, "p_static")).dropna()
            flo, fhi = boot_ci_median(fut)
            ver.append({"dataset": name, "inputs": feats_name, "decision_at_block": k + 1, "challenger": chal,
                        "promoted": bool(prom), "promoted_without_margin": bool(prom0), "brier_diff_seen": round(md, 5), "ci_seen": [round(c, 5) for c in ci],
                        "brier_diff_next_block": round(float(fut.median()), 5), "ci_next": [round(flo, 5), round(fhi, 5)],
                        "better_next_block": bool(fut.median() < 0)})
    # placebo challengers (not better by construction)
    rng = np.random.default_rng(RANDOM_SEED); wrong = []; wrong0 = []
    for rep in range(100):
        bs = tr0.sample(len(tr0), replace=True, random_state=int(rng.integers(1e9)))
        if bs[Y].nunique() < 2:
            continue
        mb = lr(Z0(bs), bs[Y]); te["p_placebo"] = mb.predict_proba(Z0(te))[:, 1]
        for k in range(1, 4):
            r = decide(te[te.block == k - 1], "placebo"); wrong.append(r[0]); wrong0.append(r[3])
    ver.append({"dataset": name, "inputs": feats_name, "decision_at_block": "placebo", "challenger": "bootstrap refit of static",
                "promoted": round(float(np.mean(wrong)), 3), "promoted_without_margin": round(float(np.mean(wrong0)), 3),
                "brier_diff_seen": len(wrong)})
    return rows, ver


# ------------------------------------------------------------------------------------------------ B
def masked(d, ask, zc):
    d = d.copy(); parts = []
    for pid, p in d.groupby("person_id", sort=False):
        p = p.copy(); a = ask.loc[p.index]
        b = p["badness"].where(a); lab = b.dropna()
        if len(lab) >= 10:
            h, z = P14.roll_label(lab)
            p["hard_today"] = h.reindex(p.index); p["checkin_z"] = z.reindex(p.index)
        else:
            p["hard_today"] = np.nan; p["checkin_z"] = np.nan
        p["badness_pmean"] = b.shift(1).expanding(min_periods=5).mean()
        last = p["date"].where(b.notna())
        p["days_since_checkin"] = (p["date"] - last.shift(1).ffill()).dt.days.clip(0, 30)
        p["asked"] = a.astype(float)
        parts.append(p)
    return pd.concat(parts)


def run_B(name, d, W, C, zc):
    s = d[zc].abs().mean(axis=1)
    med = s.groupby(d.person_id).transform(lambda x: x.shift(1).rolling(28, min_periods=7).median())
    pols = [("full", 0, pd.Series(True, index=d.index)), ("smart (watch changed)", 0, ((s > med) | s.isna() | med.isna()))]
    for q in (0.5, 0.3):                                        # random policies: 5 different random draws each
        for seed in range(5):
            pols.append((f"random {int(q * 100)}%", seed, pd.Series(np.random.default_rng(seed).random(len(d)) < q, index=d.index)))
    rows = []
    for pol, seed, ask in pols:
        dm = masked(d, ask, zc)
        share = float(ask[d["badness"].notna()].mean())
        u = dm[dm[Y].notna()]
        te = P14.walk(u, "person_id", Y, {"C": C, "WC": sorted(set(W + C))})
        for r in P14.score(te, Y, "person_id", ["C", "WC"]):
            rows.append({"dataset": name, "policy": pol, "seed": seed, "share_of_rated_days_asked": round(share, 3), **r})
    R = pd.DataFrame(rows)
    full = R[R.policy == "full"].set_index("model")["pp_auroc_median"]
    R["auroc_minus_full"] = R.apply(lambda r: round(r["pp_auroc_median"] - full[r["model"]], 3), axis=1)
    return R


if __name__ == "__main__":
    name, exp = sys.argv[1], sys.argv[2]
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    d, W, C, zc = load(name)
    if exp == "A":
        u = add_pos(d[d[Y].notna()])
        rows, ver = [], []
        for fn, f in [("C", C), ("WC", sorted(set(W + C)))]:
            r, v = run_A(name, fn, f, u); rows += r; ver += v
        A = pd.DataFrame(rows); V = pd.DataFrame(ver)
        A.to_csv(RES / f"phase18_A_{name}.csv", index=False); V.to_csv(RES / f"phase18_A_verifier_{name}.csv", index=False)
        print(A.to_string(index=False)); print(V.to_string(index=False))
    else:
        R = run_B(name, d, W, C, zc)
        R.to_csv(RES / f"phase18_B_{name}.csv", index=False)
        S = R.groupby(["policy", "model"]).agg(share=("share_of_rated_days_asked", "mean"), draws=("seed", "count"),
                                               auroc=("pp_auroc_median", "mean"), auroc_min=("pp_auroc_median", "min"),
                                               auroc_max=("pp_auroc_median", "max"), minus_full=("auroc_minus_full", "mean"),
                                               brier_skill=("brier_skill_vs_own_rate", "mean")).round(3).reset_index()
        S.insert(0, "dataset", name); S.to_csv(RES / f"phase18_B_summary_{name}.csv", index=False)
        print(S.to_string(index=False))
