"""Step 4a: how self-rated symptoms move together WITHIN a person (real data; results only leave the laptop).
For every pair of a dataset's ratings (each turned so higher = worse, DIRECTION in step4a_question_search.py):
  same day:  symptom X today with symptom Y today
  next day:  symptom X today with symptom Y tomorrow (both directions are tested as separate pairs)
Repeated-measures correlation with person bootstrap (step1c's rm_corr, min 14 days per person), BH across all tests.
Composite scores ('badness', fem-state 'mood') are left out, since they are built from the other ratings.
Clusters: per dataset, average-linkage on 1 - same-day r; a cluster = symptoms joined at r >= 0.40 (fixed before running).
Usage: python scripts/step4a_symptom_network.py <dataset> | combine
Output: reports/results/step4a_network_<dataset>.csv, step4a_network_all.csv, step4a_network_clusters.json
"""
import sys, json, itertools
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np, pandas as pd
ARG = sys.argv[1] if len(sys.argv) > 1 else "pmdata"
import step4a_question_search as Q          # its import resets sys.argv; ARG is read before
S1 = Q.S1
RES = ROOT / "reports" / "results"
LINK_R = 0.40


def run(name):
    d, labels, _ = Q.load(name)
    labels = [l for l in labels if l not in ("badness", "mood")]    # composites of the other ratings: links would be trivial
    for l in labels:
        d[l] = Q.DIRECTION[l] * d[l].astype(float)
        d[l + "__next"] = d.groupby("person_id")[l].shift(-1)
    rows = []
    for a, b in itertools.combinations(labels, 2):
        r = S1.rm_corr(d, a, b)
        if r:
            rows.append({"dataset": name, "x": a, "y": b, "lag": "same_day", **r})
    for a, b in itertools.permutations(labels, 2):
        r = S1.rm_corr(d, a, b + "__next")
        if r:
            rows.append({"dataset": name, "x": a, "y": b, "lag": "x_today_y_tomorrow", **r})
    for a in labels:
        r = S1.rm_corr(d, a, a + "__next")
        if r:
            rows.append({"dataset": name, "x": a, "y": a, "lag": "x_today_y_tomorrow", **r})
    pd.DataFrame(rows).to_csv(RES / f"step4a_network_{name}.csv", index=False)
    print(name, len(rows), "tests")


def combine():
    from scipy.cluster.hierarchy import linkage, fcluster
    A = pd.concat([pd.read_csv(f) for f in sorted(RES.glob("step4a_network_*.csv")) if f.stem != "step4a_network_all"], ignore_index=True)
    p = A.p.to_numpy(); m = len(p); o = np.argsort(p)
    q = np.empty(m); q[o] = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    A["q"] = np.minimum(q, 1).round(5); A["robust"] = (A.q < 0.05) & ((A.ci_low > 0) | (A.ci_high < 0))
    A.to_csv(RES / "step4a_network_all.csv", index=False)
    clusters = {}
    for name, g in A[A.lag == "same_day"].groupby("dataset"):
        labs = sorted(set(g.x) | set(g.y))
        if len(labs) < 3:
            continue
        R = pd.DataFrame(np.eye(len(labs)), index=labs, columns=labs)
        for _, r in g.iterrows():
            R.loc[r.x, r.y] = R.loc[r.y, r.x] = r.r_within
        D = 1 - R.to_numpy(); iu = np.triu_indices(len(labs), 1)
        cl = fcluster(linkage(D[iu], "average"), t=1 - LINK_R, criterion="distance")
        clusters[name] = [sorted(np.array(labs)[cl == c].tolist()) for c in sorted(set(cl)) if (cl == c).sum() > 1]
    lead = A[(A.lag == "x_today_y_tomorrow") & (A.x != A.y) & A.robust].sort_values("r_within", key=abs, ascending=False)
    out = {"tests": m, "robust": int(A.robust.sum()), "clusters_same_day_r_ge_0.40": clusters,
           "top_next_day_links": lead.head(25)[["dataset", "x", "y", "r_within", "ci_low", "ci_high", "n_people", "q"]].to_dict("records")}
    (RES / "step4a_network_clusters.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ["tests", "robust", "clusters_same_day_r_ge_0.40"]}, indent=1))


if __name__ == "__main__":
    combine() if ARG == "combine" else run(ARG)
