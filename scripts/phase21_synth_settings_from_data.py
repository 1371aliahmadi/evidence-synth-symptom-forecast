"""Phase 21: settings for the synthetic data generator that our own real data can answer (replacing Assume values).

1. HYPERAKTIV: inattentive (ADD) share among ADHD; stimulant use among ADHD; CPT-II raw omissions, commissions,
   hit RT SE (speed spread) for ADHD vs other patients (CPT-II is a not-X task like our tap test).
2. cpass PMDD data: premenstrual vs post-menstrual DRSP total per person, in her own SD.
3. Between-person correlation of resting HR and HRV (person means): OpenMHC hourly, LifeSnaps, IFH, fem-state.
4. fem-state: per-woman HRV change, second vs first half of the cycle (mean and SD across women, relative to her level).
5. Within-person correlation between daily rating items (PMData mood/stress/fatigue/readiness; IFH PANAS items).
6. Share of days with 45+ active minutes per person (PMData, LifeSnaps, IFH) as an 'intense workout' rate.
Aggregates only -> reports/results/phase21_synth_settings_from_data.json
"""
import sys, json, zipfile, warnings, itertools
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
from bw.config import DATA_OUT, RES, DATASETS

warnings.filterwarnings("ignore")
out = {}

# 1. HYPERAKTIV
z = zipfile.ZipFile(DATASETS / "hyperaktiv.zip")
info = pd.read_csv(z.open("patient_info.csv"), sep=";")
c = pd.read_csv(z.open("CPT_II_ConnersContinuousPerformanceTest.csv"), sep=";")
a = info[info.ADHD == 1]
out["hyperaktiv"] = {"adhd_n": int(len(a)), "inattentive_ADD_share_of_adhd": round(float(a.ADD.mean()), 3),
                     "stimulants_share_of_adhd": round(float(a.MED_Stimulants.fillna(0).mean()), 3),
                     "sex_counts_adhd": a.SEX.value_counts().to_dict()}
m = info[["ID", "ADHD"]].merge(c, on="ID")
for col in ["Percent Omissions", "Percent Commissions", "Raw Score HitRT", "Raw Score HitSE"]:
    g = m.groupby("ADHD")[col]
    out["hyperaktiv"][col] = {"adhd_median": round(float(g.median().get(1, np.nan)), 2), "other_median": round(float(g.median().get(0, np.nan)), 2),
                              "adhd_iqr": [round(float(g.quantile(0.25).get(1)), 2), round(float(g.quantile(0.75).get(1)), 2)],
                              "other_iqr": [round(float(g.quantile(0.25).get(0)), 2), round(float(g.quantile(0.75).get(0)), 2)],
                              "n": [int((m.ADHD == 1).sum()), int((m.ADHD == 0).sum())]}

# 2. cpass PMDD
p = pd.read_csv(DATASETS / "cpass_PMDD" / "PMDD_data.csv")
tot = p.groupby(["subject", "cycle", "phase", "day"])["drsp_score"].sum().reset_index()
eff = []
for s, g in tot.groupby("subject"):
    sd = g.drsp_score.std()
    pre, post = g[g.phase == "pre"].drsp_score.mean(), g[g.phase == "post"].drsp_score.mean()
    if sd and sd > 0 and np.isfinite(pre) and np.isfinite(post):
        eff.append((pre - post) / sd)
eff = np.array(eff)
out["cpass_pmdd"] = {"subjects": int(len(eff)), "pre_minus_post_in_own_sd_median": round(float(np.median(eff)), 2),
                     "iqr": [round(float(np.percentile(eff, 25)), 2), round(float(np.percentile(eff, 75)), 2)],
                     "note": "PMDD-assessment sample (not all meet PMDD); 'pre' = 7 days before menses, 'post' = days after menses as coded in the data"}

# 3 + 5 + 6 on daily tables
def person_corr(d, a, b):
    m = d.groupby("person_id")[[a, b]].mean().dropna()
    return round(float(m[a].corr(m[b])), 3), int(len(m))
out["rhr_hrv_between_person_r"] = {}
for n in ["openmhc_hourly", "lifesnaps", "ifh"]:
    d = pd.read_parquet(DATA_OUT / f"daily_{n}.parquet")
    keep = d.groupby("person_id")[["rhr", "hrv"]].count().min(axis=1) >= 20
    d = d[d.person_id.isin(keep[keep].index)]
    out["rhr_hrv_between_person_r"][n] = person_corr(d, "rhr", "hrv")
sys.argv = [sys.argv[0]]
import phase13_femstate as p13
f, _ = p13.load()
f["person_id"] = f["pid"]
out["rhr_hrv_between_person_r"]["femstate"] = person_corr(f, "rhr", "hrv")

# 4. fem-state per-woman HRV change, second vs first half (fresh not needed: watch data)
rows = []
for pid, g in f.groupby("pid"):
    g = g[g.cyc >= 0]
    if g.empty:
        continue
    L = g.groupby("cyc").dsl.max().median()
    second = g.dsl > (L - 14)
    h1, h2 = g.loc[~second, "hrv"].mean(), g.loc[second, "hrv"].mean()
    if np.isfinite(h1) and np.isfinite(h2) and h1 > 0:
        rows.append((h2 - h1) / h1)
rows = np.array(rows)
out["femstate_hrv_second_half_rel"] = {"women": int(len(rows)), "mean": round(float(rows.mean()), 3), "sd_between_women": round(float(rows.std()), 3),
                                       "share_lower": round(float((rows < 0).mean()), 3)}

# 5. inter-item correlations within person
def item_r(d, items):
    rs = []
    for pid, g in d.groupby("person_id"):
        g = g[items].dropna()
        if len(g) >= 20:
            cm = g.corr(method="spearman").values
            rs.append(np.nanmean(np.abs(cm[np.triu_indices(len(items), 1)])))
    return round(float(np.nanmedian(rs)), 3), len(rs)
out["inter_item_abs_r_within_person"] = {
    "pmdata": item_r(pd.read_parquet(DATA_OUT / "daily_pmdata.parquet"), ["lab_mood", "lab_stress", "lab_fatigue", "lab_readiness"]),
    "ifh_negative_items": item_r(pd.read_parquet(DATA_OUT / "daily_ifh.parquet"), ["lab_upset", "lab_nervous", "lab_irritable"]),
    "ifh_positive_items": item_r(pd.read_parquet(DATA_OUT / "daily_ifh.parquet"), ["lab_attentive", "lab_alert", "lab_determined"])}

# 6. days with 45+ active minutes
out["share_days_active_45min"] = {}
for n in ["pmdata", "lifesnaps", "ifh"]:
    d = pd.read_parquet(DATA_OUT / f"daily_{n}.parquet")
    s = d.dropna(subset=["active_min"]).groupby("person_id").active_min.apply(lambda x: (x >= 45).mean() if len(x) >= 20 else np.nan).dropna()
    out["share_days_active_45min"][n] = {"median_person_share": round(float(s.median()), 3), "people": int(len(s))}

(RES / "phase21_synth_settings_from_data.json").write_text(json.dumps(out, indent=1, default=str))
print(json.dumps(out, indent=1, default=str))
