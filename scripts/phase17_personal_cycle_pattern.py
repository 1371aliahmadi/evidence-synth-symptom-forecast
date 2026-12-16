"""Phase 17: personal cycle pattern (bw/cycle_pattern.py) tested on fem-state (real cycles, 43 women).

Questions
1. How many women show a reliable personal cycle pattern in their harder-day score (mood swings, stress, fatigue)?
   Body symptoms (cramps, bloating, headaches, sore breasts) are run too as a positive control: they should be tied to
   the period in most women if the method works.
2. False alarms: the same test on mismatched data (woman A's scores with woman B's cycle days), 3 pairings each.
3. Does a pattern repeat? Women with two ~90-day stretches: find the hardest window in stretch 1, check stretch 2.
Uses 'fresh' symptom rows (rows identical to the day before dropped), as in phase 13. Aggregates only.
Usage: python scripts/phase17_personal_cycle_pattern.py
"""
import sys, json
from pathlib import Path
sys.argv = [sys.argv[0], "fresh"]                     # phase13.load reads 'fresh' from argv
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import phase13_femstate as p13
from bw.cycle_pattern import personal_pattern, WINDOWS
from bw.config import RES

d, _ = p13.load()


def frame(p):
    """cycle frame for one stretch (no dates in fem-state: positions t are days)."""
    st = p.loc[p.start == 1, "t"].values
    nxt = pd.Series([st[st > t].min() if (st > t).any() else np.nan for t in p["t"]], index=p.index)
    return pd.DataFrame({"cycle": p["cyc"].values, "cday": p["dsl"].values, "to_next": (nxt - p["t"]).values}, index=p.index)


def per_woman(score_col):
    rows = []
    for pid, P in d.groupby("pid"):
        parts, off = [], 0
        for ps, p in P.groupby("ps"):
            f = frame(p); f.loc[f.cycle >= 0, "cycle"] += off; off = int(f.cycle.max()) + 1 if (f.cycle >= 0).any() else off
            parts.append(f)
        F = pd.concat(parts)
        r = personal_pattern(P[score_col], F)
        rows.append({"pid": pid, "score": score_col, **{k: v for k, v in r.items() if k != "by_window_sd"}})
    return pd.DataFrame(rows)


out = {}
R = pd.concat([per_woman("mood"), per_woman("body")])
for sc in ["mood", "body"]:
    r = R[(R.score == sc) & (R.available == True)]
    out[sc] = {"women_tested": int(len(r)), "pattern_found": int(r.pattern_found.sum()),
               "share": round(float(r.pattern_found.mean()), 3),
               "hardest_window_counts": r.loc[r.pattern_found == True, "hardest_window"].value_counts().to_dict(),
               "median_difference_sd_when_found": round(float(r.loc[r.pattern_found == True, "difference_sd"].median()), 2)
               if r.pattern_found.any() else None}

# 2. false alarms on mismatched data
rng = np.random.default_rng(11)
st = {ps: p for ps, p in d.groupby("ps")}
keys = list(st)
fa = {"mood": [], "body": []}
for sc in fa:
    for k in keys:
        for _ in range(3):
            j = keys[rng.integers(len(keys))]
            while st[j].pid.iloc[0] == st[k].pid.iloc[0]:
                j = keys[rng.integers(len(keys))]
            n = min(len(st[k]), len(st[j]))
            s = st[k][sc].iloc[:n].reset_index(drop=True); f = frame(st[j]).iloc[:n].reset_index(drop=True)
            r = personal_pattern(s, f, n_perm=500)
            if r["available"]:
                fa[sc].append(r["pattern_found"])
    out[sc]["false_alarm_rate_mismatched"] = round(float(np.mean(fa[sc])), 3)
    out[sc]["mismatched_tests"] = len(fa[sc])

# 3. repeat across stretches
for sc in ["mood", "body"]:
    rep = []
    for pid, P in d.groupby("pid"):
        if P.ps.nunique() < 2:
            continue
        a, b = [p for _, p in P.groupby("ps")][:2]
        ra, rb = personal_pattern(a[sc], frame(a)), personal_pattern(b[sc], frame(b))
        if ra.get("available") and rb.get("available"):
            rep.append({"found_1": ra["pattern_found"], "found_2": rb["pattern_found"],
                        "win_1": max(ra["by_window_sd"], key=ra["by_window_sd"].get),
                        "win_2": max(rb["by_window_sd"], key=rb["by_window_sd"].get),
                        "diff_2_in_win_1": rb["by_window_sd"].get(max(ra["by_window_sd"], key=ra["by_window_sd"].get))})
    rep = pd.DataFrame(rep)
    if len(rep):
        f1 = rep[rep.found_1]
        out[sc]["repeat"] = {"women_with_two_stretches": int(len(rep)), "found_in_stretch_1": int(len(f1)),
                             "same_hardest_window_in_stretch_2": int((f1.win_1 == f1.win_2).sum()),
                             "still_worse_in_stretch_2 (diff>0)": int((f1.diff_2_in_win_1 > 0).sum()),
                             "found_again_in_stretch_2": int(f1.found_2.sum()),
                             "same_hardest_window_all_women": round(float((rep.win_1 == rep.win_2).mean()), 3),
                             "chance_same_window": 0.25}

(RES / "phase17_personal_cycle_pattern.json").write_text(json.dumps(out, indent=1, default=str))
print(json.dumps(out, indent=1, default=str))
