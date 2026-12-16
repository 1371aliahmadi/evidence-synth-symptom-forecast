"""Phase 12b: irregular-cycle flag, FIGO 2018 spread rule as before vs 'robust' (one outlier cycle ignored, 4+ cycles).

Data: Creighton charting cycle lengths (Utah, CrMcyclelength_share.csv; conception cycles removed) and
menstruationdata.csv (NeuroSync repository; period start dates per woman). Women with 3+ complete cycles of
10-120 days. Shares of women flagged 'worth checking' and 'keep an eye on' under both rules.
Usage: python scripts/phase12b_figo_robust.py
"""
import sys, json, zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from bw.config import DATASETS, HACKATHON, RES
from bw import flags as F


def creighton():
    c = pd.read_csv(DATASETS / "CrMcyclelength_share.csv", encoding="utf-8-sig")
    c = c[c["conception_cycle"].astype(str).str.lower() != "yes"]
    return {w: g.sort_values("cycle_number")["cycle_length"].dropna().astype(int).tolist() for w, g in c.groupby("new_id")}


def menstruationdata():
    z = zipfile.ZipFile(HACKATHON / "NeuroSync-hello-world.zip")
    m = pd.read_csv(z.open("NeuroSync-hello-world/menstruationdata.csv"), sep=";")
    m["Date"] = pd.to_datetime(m["Date"], errors="coerce", dayfirst=True)
    m = m[(m["Date"] < "2027-01-01")].dropna(subset=["Date"])
    out = {}
    for w, g in m.groupby("Woman"):
        s = g["Date"].drop_duplicates().sort_values()
        out[w] = [int(x) for x in s.diff().dt.days.dropna()]
    return out


def evaluate(cycles):
    res = {"women": 0}
    for name, robust in [("FIGO spread rule (as before)", False), ("robust: one outlier cycle ignored", True)]:
        worth = watch = 0; n = 0
        for L in cycles.values():
            L = [x for x in L if 10 <= x <= 120]
            if len(L) < 3:
                continue
            n += 1
            f = [x["condition"] for x in F.cycle_flags(L, robust=robust)]
            worth += "Irregular or unusual cycles" in f
            watch += ("One unusual cycle" in f) or ("Cycle variation at the upper normal limit" in f)
        res["women"] = n
        res[name] = {"worth_checking": worth, "share_worth_checking": round(worth / n, 3),
                     "keep_an_eye_on": watch, "share_keep_an_eye_on": round(watch / n, 3)}
    return res


if __name__ == "__main__":
    out = {"creighton": evaluate(creighton()), "menstruationdata": evaluate(menstruationdata())}
    (RES / "phase12b_figo_robust.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
