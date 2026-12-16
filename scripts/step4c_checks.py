"""Step 4c: the three checks of docs/STEP4B_PLAN.md (Q6 context links, Q5 medication x cycle, symptom trends) on SYNTHETIC v1.7,
where the truth is known. Bench people only (W1701-2000, M0851-1000); methods and thresholds fixed here before running.

Q6 "What came with my harder days?"  Per person: her rating-based hard days vs her other days, two-sided Mann-Whitney test per
   context (p < 0.05; also with Benjamini-Hochberg across the contexts of one person). Needs >= 10 hard and >= 10 other days.
   Contexts with a built-in link to the hidden state (should be found more often than 5%): sleep length, resting HR,
   respiratory rate, steps. Contexts with NO link (should be found in about 5% only = false links): noise (everyone);
   cramps and breast tenderness in women without a cyclical pattern and without PMDD (for them the cycle does not move
   the hard days, so any link is false).
Q5 "Does my medication feel weaker in part of my cycle?"  Medicated women with a natural cycle. Per window (week before,
   period days 1-3, days 4-8): difference-in-differences of her daily rating score (skipped minus full-dose days, inside
   minus outside the window), permutation test of the window labels (300 shuffles); flagged if the smallest p of the three
   windows is below 0.05/3 and the effect is in the expected direction (less relief inside). Windows from the truth calendar
   (optimistic: the app has to estimate them from her period log). Truth: affected = cyclical responder (v1.7 loses 50% of
   the relief in her window); not affected = other medicated natural-cycle women.
Trends (areas 2, 4, 8) "spike-in" test: half of the bench people, chosen at random, get a shift from day 91 on: restless and
   sensory-overload answers +1 point (capped at 5), sleep 30 min shorter. The trend card compares her last 14 days with the
   56 days before (Mann-Whitney, p < 0.01, shift in the stated direction for a hit); checked 2, 4 and 6 weeks after the shift.
   Hits in shifted people = found; flags in unshifted people (either direction) = false trends. Also: found at any of the three
   checks. (The 56-day comparison window slowly takes in the new level, so a shift is easiest to see in the first weeks.)
Usage: python scripts/step4c_checks.py [v1_7_fixed]          Output: reports/results/step4c_checks_<version>.json
"""
import sys, json, time, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
warnings.filterwarnings("ignore")
VER = sys.argv[1] if len(sys.argv) > 1 else "v1_7_fixed"
SRC = ROOT / "data" / "synthetic" / VER; RES = ROOT / "reports" / "results"
t0 = time.time(); log = lambda *x: print(f"[{time.time()-t0:5.0f}s]", *x, flush=True)
ITEMS = ["mood", "calm", "energy", "focus", "task_start"]


def bench(pid):
    n = int(pid[1:]); return (pid[0] == "W" and n > 1700) or (pid[0] == "M" and n > 850)


P = pd.read_parquet(SRC / "persons.parquet"); P = P[P.person_id.map(bench)].set_index("person_id")
D = pd.read_parquet(SRC / "daily.parquet"); D = D[D.person_id.isin(P.index)]
R = pd.read_parquet(SRC / "truth.parquet", columns=["person_id", "day", "hard_rated", "cycle_window"]); R = R[R.person_id.isin(P.index)]
D = D.merge(R, on=["person_id", "day"]).sort_values(["person_id", "day"]).reset_index(drop=True)
D["bad"] = -D[ITEMS].mean(axis=1)
log("bench people", len(P), "days", len(D))
out = {"version": VER, "label": "SYNTHETIC", "people": int(len(P))}


def mw(a, b):
    a = a[~np.isnan(a)]; b = b[~np.isnan(b)]
    if len(a) < 10 or len(b) < 10 or (np.unique(np.r_[a, b]).size < 2):
        return np.nan
    return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)


def bh(p):
    p = np.asarray(p, float); ok = ~np.isnan(p); q = np.full(len(p), np.nan)
    if ok.sum():
        x = p[ok]; o = np.argsort(x); m = len(x)
        qq = np.minimum.accumulate((x[o] * m / np.arange(1, m + 1))[::-1])[::-1]; tmp = np.empty(m); tmp[o] = qq; q[ok] = tmp
    return q


# ------------------------------------------------------------------ Q6
CTX = {"sleep_min": "linked", "rhr": "linked", "resp_rate": "linked", "steps": "linked",
       "noise_dba": "null", "pain": "null_if_no_pattern", "breast_tenderness": "null_if_no_pattern"}
rows = []
for pid, g in D.groupby("person_id"):
    h = g.hard_rated.to_numpy()
    ps = [mw(g[c].to_numpy(float)[h == 1], g[c].to_numpy(float)[h == 0]) for c in CTX]
    qs = bh(ps); p = P.loc[pid]
    no_pattern = (p.sex == "female") and p.cyclical_responder == 0 and p.pmdd == 0
    for (c, kind), pv, qv in zip(CTX.items(), ps, qs):
        if kind == "null_if_no_pattern" and not no_pattern:
            continue
        rows.append({"person": pid, "context": c, "kind": "linked" if kind == "linked" else "null", "p": pv, "q": qv})
Q6 = pd.DataFrame(rows).dropna(subset=["p"])
out["q6"] = {c: {"kind": g.kind.iloc[0], "people_tested": int(len(g)), "flagged_p05": round(float((g.p < 0.05).mean()), 3),
                 "flagged_bh05": round(float((g.q < 0.05).mean()), 3)} for c, g in Q6.groupby("context")}
out["q6_summary"] = {k: {"flagged_p05": round(float((g.p < 0.05).mean()), 3), "flagged_bh05": round(float((g.q < 0.05).mean()), 3),
                         "tests": int(len(g))} for k, g in Q6.groupby("kind")}
log("Q6", out["q6_summary"])

# ------------------------------------------------------------------ Q5
rng = np.random.default_rng(20261210)
WINS = ["week_before", "period_1_3", "days_4_8"]


def did(bad, skip, inw):
    a = bad[skip & inw].mean() - bad[~skip & inw].mean(); b = bad[skip & ~inw].mean() - bad[~skip & ~inw].mean()
    return a - b                       # negative = smaller skip-vs-full gap inside the window = weaker medication there


rows = []
med = P[(P.medication != "none") & (P.cycle_status == "natural")]
for pid, p in med.iterrows():
    g = D[(D.person_id == pid) & D.bad.notna() & D.medication_taken.isin(["full", "skipped"])]
    bad = g.bad.to_numpy(); skip = (g.medication_taken == "skipped").to_numpy(); best = (np.nan, np.nan, None)
    for w in WINS:
        inw = (g.cycle_window == w).to_numpy()
        if (skip & inw).sum() < 3 or (~skip & inw).sum() < 3 or (skip & ~inw).sum() < 3:
            continue
        obs = did(bad, skip, inw)
        perm = np.array([did(bad, skip, rng.permutation(inw)) for _ in range(300)])
        pv = (np.sum(np.abs(perm) >= abs(obs)) + 1) / 301
        if np.isnan(best[0]) or pv < best[0]:
            best = (pv, obs, w)
    rows.append({"person": pid, "affected": int(p.cyclical_responder == 1), "window_true": p.responder_window, "p_min": best[0],
                 "effect": best[1], "window_found": best[2]})
Q5 = pd.DataFrame(rows)
Q5["flag"] = (Q5.p_min < 0.05 / 3) & (Q5.effect < 0)
out["q5"] = {"medicated_natural_women": int(len(Q5)), "testable": int(Q5.p_min.notna().sum()),
             "found_in_affected": round(float(Q5[Q5.affected == 1].flag.mean()), 3) if (Q5.affected == 1).any() else None,
             "false_in_not_affected": round(float(Q5[Q5.affected == 0].flag.mean()), 3) if (Q5.affected == 0).any() else None,
             "n_affected": int((Q5.affected == 1).sum()), "n_not_affected": int((Q5.affected == 0).sum()),
             "note": "windows from the truth calendar (optimistic); ovulatory responders cannot be found with these three windows"}
log("Q5", out["q5"])

# ------------------------------------------------------------------ trends (spike-in)
SIG = {"restless_impulsive": +1, "sensory_overload": +1, "sleep_min": -1}
shifted = set(rng.choice(P.index.to_numpy(), len(P) // 2, replace=False))
rows = []
for pid, g in D.groupby("person_id"):
    g = g.set_index("day")
    for s, sign in SIG.items():
        x = g[s].astype(float).copy()
        if pid in shifted:
            m = x.index >= 91
            x[m] = np.clip(x[m] + 1, 1, 5) if s != "sleep_min" else x[m] - 30
        for wk in (2, 4, 6):
            t = 90 + 7 * wk
            rec = x.loc[t - 13:t].to_numpy(); base = x.loc[t - 69:t - 14].to_numpy()
            rec = rec[~np.isnan(rec)]; base = base[~np.isnan(base)]
            if len(rec) < 7 or len(base) < 20 or np.unique(np.r_[rec, base]).size < 2:
                continue
            pv = float(mannwhitneyu(rec, base, alternative="two-sided").pvalue); d = np.mean(rec) - np.mean(base)
            rows.append({"person": pid, "signal": s, "weeks_after": wk, "shifted": int(pid in shifted),
                         "flag_any": int(pv < 0.01), "hit": int(pv < 0.01 and np.sign(d) == sign)})
TR = pd.DataFrame(rows)
out["trends"] = {s: {f"{wk}_weeks": {"found_in_shifted": round(float(g[(g.shifted == 1) & (g.weeks_after == wk)].hit.mean()), 3),
                                     "false_in_unshifted": round(float(g[(g.shifted == 0) & (g.weeks_after == wk)].flag_any.mean()), 3),
                                     "people": int((g.weeks_after == wk).sum())} for wk in (2, 4, 6)} for s, g in TR.groupby("signal")}
anyhit = TR.groupby(["signal", "person", "shifted"]).agg(hit=("hit", "max"), flag=("flag_any", "max")).reset_index()
for s_, g in anyhit.groupby("signal"):
    out["trends"][s_]["by_6_weeks_any_check"] = {"found_in_shifted": round(float(g[g.shifted == 1].hit.mean()), 3),
                                                 "false_in_unshifted": round(float(g[g.shifted == 0].flag.mean()), 3)}
out["trends_note"] = "spike-in: +1 point on restless / overload answers, -30 min sleep, from day 91 in a random half of the bench people"
log("trends", json.dumps(out["trends"]))
(RES / f"step4c_checks_{VER}.json").write_text(json.dumps(out, indent=1, default=float))
log("done", f"step4c_checks_{VER}.json")
