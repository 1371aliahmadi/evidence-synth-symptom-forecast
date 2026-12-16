"""Phase 22: close remaining assumed settings of the synthetic data generator with our own data (aggregates only).

1. fem-state: luteal phase length (run of 'Luteal' days that ends at a period start), RHR curve by days before the period,
   cramps by cycle day (pain), stress runs.
2. Stress periods: runs of 5+ days with stress >= her own 80th percentile (PMData lab_stress, fem-state stress):
   how often, how long, and sleep / bedtime / HRV / rating during them vs other days (within person).
3. Check-in floor and fading spread: per-person 30-day check-in rates (PMData, IFH, LifeSnaps).
4. Carry-over spread: per-person lag-1 r of the daily rating.
5. Scale use: share of people who never use either end of a 1-5 item (PMData).
6. Active / sedentary minutes from steps, within person (PMData, LifeSnaps).
7. Night wear: share of worn days (steps present) with sleep present; temperature sensor: share of OpenMHC people with
   any wrist temperature.
8. Intense workout (45+ active min): next-night HRV and same-day rating vs other days, within person.
9. HYPERAKTIV CPT-II speed spread in ms: hit-time SE x sqrt(hits), hits = 324 targets - omissions.
Output: reports/results/phase22_close_assumptions.json
"""
import sys, json, zipfile, warnings
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
from bw.config import DATA_OUT, RES, DATASETS

warnings.filterwarnings("ignore")
out = {}
q = lambda x, p: round(float(np.nanpercentile(x, p)), 3)
med = lambda x: round(float(np.nanmedian(x)), 3)


def load(n):
    d = pd.read_parquet(DATA_OUT / f"daily_{n}.parquet")
    d["date"] = pd.to_datetime(d["date"])
    return d.sort_values(["person_id", "date"])


# ---------------------------------------------------------------- 1. fem-state cycle details
sys.argv = [sys.argv[0]]
import phase13_femstate as p13
f, _ = p13.load()
f = f.sort_values(["ps", "t"])
lut = []
for ps, g in f.groupby("ps"):
    ph = g["phase"].values; st = g["start"].values
    i = 0
    while i < len(ph):
        if ph[i] == "Luteal":
            j = i
            while j < len(ph) and ph[j] == "Luteal":
                j += 1
            prev_ok = i > 0 and ph[i - 1] in ("Fertility", "Follicular")
            if prev_ok and j < len(ph) and st[j] == 1:          # complete run, ends at an observed period start
                lut.append({"pid": g.pid.iloc[0], "len": j - i})
            i = j
        else:
            i += 1
L = pd.DataFrame(lut)
pm = L.groupby("pid")["len"].mean()
within = L.groupby("pid")["len"].std().dropna()
out["femstate_luteal_len"] = {"runs": int(len(L)), "women": int(L.pid.nunique()), "mean": round(float(L.len.mean()), 2),
                              "sd_all": round(float(L.len.std()), 2), "sd_between_women_of_means": round(float(pm.std()), 2),
                              "within_woman_sd_median": med(within), "p5_p95": [q(L.len, 5), q(L.len, 95)],
                              "note": "phase labels inferred in the dataset (Fertility = ovulation window)"}
# RHR by days before the next period start, relative to her own mean
f["to_next"] = np.nan
for ps, g in f.groupby("ps"):
    st = g.loc[g.start == 1, "t"].values
    for t_ in g.t.values:
        nxt = st[st > t_]
        if len(nxt):
            f.loc[g.index[g.t.values == t_], "to_next"] = nxt[0] - t_
f["rhr_dev"] = f["rhr"] - f.groupby("ps")["rhr"].transform("mean")
curve = f[(f.to_next >= 1) & (f.to_next <= 20)].groupby("to_next")["rhr_dev"].mean().round(2)
out["femstate_rhr_by_days_before_period"] = {int(k): float(v) for k, v in curve.items()}
# cramps by cycle day (values 1..5 in the file, 1 = none): none / mild (2-3) / strong (4-5)
cr = f["cramps"]
grp = np.where(f.dsl <= 3, "period_days_1_3", np.where(f.dsl <= 8, "days_4_8", "other"))
pain = {}
for gname in ["period_days_1_3", "days_4_8", "other"]:
    x = cr[(grp == gname) & cr.notna()]
    pain[gname] = {"n": int(len(x)), "none": round(float((x <= 1).mean()), 3), "mild": round(float(((x > 1) & (x <= 3)).mean()), 3),
                   "strong": round(float((x > 3).mean()), 3)}
out["femstate_cramps"] = pain


# ---------------------------------------------------------------- 2. stress periods
def stress_runs(d, col, label, min_len=5):
    rows, eff = [], []
    for pid, g in d.groupby("person_id"):
        g = g.set_index("date").asfreq("D")
        s = g[col]
        if s.notna().sum() < 60:
            continue
        hi = (s >= s.quantile(0.8)) & s.notna()
        run = (hi != hi.shift()).cumsum()
        lens = hi.groupby(run).agg(["first", "size"])
        lens = lens[lens["first"]]["size"]
        ep = lens[lens >= min_len]
        days = int(s.notna().sum())
        in_ep = pd.Series(False, index=g.index)
        for r_id in ep.index:
            in_ep[run == r_id] = True
        rows.append({"pid": pid, "episodes": len(ep), "days": days, "lens": list(ep.values)})
        if in_ep.sum() >= 5:
            e = {}
            for c, rel in [("sleep_min", False), ("sleep_onset_h", False), ("hrv", True), ("badness", False)]:
                if c in g and g[c].notna().sum() > 20:
                    a, b = g.loc[in_ep, c].mean(), g.loc[~in_ep, c].mean()
                    if rel and b:
                        e[c] = (a - b) / b
                    elif c == "badness":
                        e[c] = (a - b) / (g[c].std() or np.nan)
                    else:
                        e[c] = a - b
            eff.append(e)
    R = pd.DataFrame(rows); E = pd.DataFrame(eff)
    alll = [x for l in R.lens for x in l]
    return {"people": int(len(R)), "episodes": int(R.episodes.sum()), "rate_per_day": round(float(R.episodes.sum() / R.days.sum()), 4),
            "people_with_any": int((R.episodes > 0).sum()), "length_median": med(alll) if alll else None,
            "length_p10_p90": [q(alll, 10), q(alll, 90)] if alll else None,
            "effects_median": {c: round(float(E[c].median()), 3) for c in E} if len(E) else {}, "people_with_effects": int(len(E)),
            "definition": f"run of {min_len}+ days with {label} >= her own 80th percentile"}


_p = load("pmdata"); _p["stress_inv"] = 6 - _p["lab_stress"]          # PMData stress: 5 = relaxed (r = +0.40 with mood)
out["stress_periods"] = {"pmdata": stress_runs(_p, "stress_inv", "PMData stress (inverted, 5 = most stressed)")}
fs = f.rename(columns={"ps": "person_id"}).copy()
fs["date"] = pd.Timestamp("2022-01-01") + pd.to_timedelta(fs["t"], unit="D")
fs["stress_sym"] = f["stress"]
out["stress_periods"]["femstate"] = stress_runs(fs, "stress_sym", "fem-state stress symptom")


# ---------------------------------------------------------------- 3-4. check-in behaviour, carry-over
def checkin(d):
    rows, lag = [], []
    for pid, g in d.groupby("person_id"):
        g = g.set_index("date").asfreq("D")
        if len(g) < 90:
            continue
        has = g["badness"].notna().astype(float)
        blocks = [has.iloc[i:i + 30].mean() for i in range(0, len(has) - 29, 30)]
        wk = np.arange(len(blocks)) * 30 / 7
        slope = np.polyfit(wk, blocks, 1)[0] if len(blocks) >= 3 else np.nan
        rows.append({"min_block": min(blocks), "last_block": blocks[-1], "slope_per_week": slope})
        b = g["badness"]
        if b.notna().sum() >= 30:
            lag.append(b.corr(b.shift(1)))
    R = pd.DataFrame(rows)
    return {"people": int(len(R)), "lowest_30d_rate_median": med(R.min_block), "lowest_30d_rate_p10": q(R.min_block, 10),
            "slope_per_week_median": round(float(R.slope_per_week.median()), 4), "slope_per_week_sd": round(float(R.slope_per_week.std()), 4),
            "lag1_people": len(lag), "lag1_median": med(lag), "lag1_sd_between_people": round(float(np.nanstd(lag)), 3)}


out["checkin"] = {n: checkin(load(n)) for n in ["pmdata", "ifh", "lifesnaps"]}

# ---------------------------------------------------------------- 5. scale use (PMData 1-5 items)
p = load("pmdata")
items = ["lab_mood", "lab_stress", "lab_fatigue"]
narrow = []
for pid, g in p.groupby("person_id"):
    x = g[items].dropna()
    if len(x) >= 30:
        uses_end = ((x == 1) | (x == 5)).any().any()
        narrow.append(not uses_end)
out["scale_use_pmdata"] = {"people": len(narrow), "share_never_using_1_or_5": round(float(np.mean(narrow)), 3)}


# ---------------------------------------------------------------- 6. active / sedentary from steps
def act(d):
    sl, rs, sed = [], [], []
    for pid, g in d.groupby("person_id"):
        x = g[["steps", "active_min", "sedentary_min"]].dropna()
        if len(x) >= 30 and x.steps.std() > 0:
            b, a = np.polyfit(x.steps / 1000, x.active_min, 1)
            sl.append(b); rs.append(np.std(x.active_min - (a + b * x.steps / 1000)))
            sed.append(x.sedentary_min.mean())
    return {"people": len(sl), "active_min_per_1000_steps_median": med(sl), "residual_sd_median": med(rs),
            "sedentary_min_mean_median": med(sed)}


out["active_from_steps"] = {n: act(load(n)) for n in ["pmdata", "lifesnaps"]}


# ---------------------------------------------------------------- 7. night wear, temperature sensor
def night(d):
    s = []
    for pid, g in d.groupby("person_id"):
        w = g["steps"].notna()
        if w.sum() >= 30:
            s.append(g.loc[w, "sleep_min"].notna().mean())
    return {"people": len(s), "share_worn_days_with_sleep_median": med(s), "p25_p75": [q(s, 25), q(s, 75)]}


out["night_wear"] = {n: night(load(n)) for n in ["pmdata", "lifesnaps", "openmhc_hourly"]}
om = pd.read_parquet(DATA_OUT / "daily_openmhc.parquet", columns=["person_id", "temp_night", "rhr"])
act_p = om.groupby("person_id")["rhr"].count() >= 20
tp = om[om.person_id.isin(act_p[act_p].index)].groupby("person_id")["temp_night"].count()
out["openmhc_temp_sensor"] = {"people_with_20plus_rhr_days": int(len(tp)), "share_with_any_wrist_temp": round(float((tp > 0).mean()), 3),
                              "share_with_20plus_temp_days": round(float((tp >= 20).mean()), 3)}


# ---------------------------------------------------------------- 8. intense workout effects
def workout(d):
    h, r = [], []
    for pid, g in d.groupby("person_id"):
        g = g.set_index("date").asfreq("D")
        wo = g["active_min"] >= 45
        nxt_hrv = g["hrv"].shift(-1)
        if wo.sum() >= 5 and (~wo & g.active_min.notna()).sum() >= 5 and nxt_hrv.notna().sum() > 20:
            a, b = nxt_hrv[wo].mean(), nxt_hrv[~wo & g.active_min.notna()].mean()
            if b:
                h.append((a - b) / b)
            if g["badness"].notna().sum() > 20:
                r.append((g.loc[wo, "badness"].mean() - g.loc[~wo & g.active_min.notna(), "badness"].mean()) / g["badness"].std())
    st, ac = [], []
    for pid, g in d.groupby("person_id"):
        x = g.dropna(subset=["active_min", "steps"]); wo = x.active_min >= 45
        if wo.sum() >= 5 and (~wo).sum() >= 5:
            st.append(x.steps[wo].mean() - x.steps[~wo].mean()); ac.append(x.active_min[wo].mean() - x.active_min[~wo].mean())
    return {"people_hrv": len(h), "next_night_hrv_rel_median": med(h), "people_rating": len(r), "same_day_rating_sd_median": med(r),
            "steps_diff_median": med(st), "active_diff_median": med(ac), "people_steps": len(st)}


out["workout"] = {n: workout(load(n)) for n in ["pmdata", "lifesnaps"]}

# ---------------------------------------------------------------- 9. HYPERAKTIV CPT-II speed spread in ms
z = zipfile.ZipFile(DATASETS / "hyperaktiv.zip")
info = pd.read_csv(z.open("patient_info.csv"), sep=";")
c = pd.read_csv(z.open("CPT_II_ConnersContinuousPerformanceTest.csv"), sep=";")
m = info[["ID", "ADHD"]].merge(c, on="ID")
m["hits"] = 324 - m["Raw Score Omissions"]
m["rt_sd_ms"] = m["Raw Score HitSE"] * np.sqrt(m["hits"].clip(lower=1))
out["cpt_rt_sd_ms"] = {"adhd_median": med(m.loc[m.ADHD == 1, "rt_sd_ms"]), "other_median": med(m.loc[m.ADHD == 0, "rt_sd_ms"]),
                       "n": [int((m.ADHD == 1).sum()), int((m.ADHD == 0).sum())],
                       "note": "SD = hit-time SE x sqrt(hits); CPT-II has 324 targets; assumes Hit SE is SD/sqrt(n)"}
# day-to-day noise of the tests cannot be measured (one session per person)

(RES / "phase22_close_assumptions.json").write_text(json.dumps(out, indent=1, default=str))
print(json.dumps(out, indent=1, default=str))
