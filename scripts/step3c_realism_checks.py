"""Step 3c: realism checks of synthetic v1.6 (fixed and randomised), with v1.5 as the reference. All inputs are SYNTHETIC,
except the real-data targets, which are read from saved results (no real rows are loaded here).

Per version (run one at a time, each call well under 3 minutes):
  1. signals   : phase 19/20 statistics (level, spreads, day-to-day r, weekend, missing) for women and men separately,
                 with the phase 20 verdict against the real ranges (spec section 6.1)
  2. sex       : levels and spreads by sex vs our real aggregates (reports/results/step3a_aggregates.json, OpenMHC)
  3. targets   : every v1.6 paper value we built in, measured back from the generated data, vs its target
  4. corr      : within-person same-day links (phase 19 code + new pairs); real step 1c: largest robust |r| = 0.22
  5. cycle     : luteal minus rest, naturally cycling women (fem-state: RHR +2.5 bpm, HRV lower, temperature higher)
  6. behaviour : check-in behaviour (phase 19 code)
Usage : python scripts/step3c_realism_checks.py v1_6_fixed      (or v1_6_random, v1_5)
        python scripts/step3c_realism_checks.py summary         (combines the saved per-version files)
Output: reports/results/step3c_realism_<version>_*.csv / .json and step3c_realism_summary.csv
"""
import sys, json, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np, pandas as pd

warnings.filterwarnings("ignore")
RES = ROOT / "reports" / "results"
SYN = ROOT / "data" / "synthetic"
ITEMS = ["mood", "calm", "energy", "focus", "task_start"]
ARG = sys.argv[1] if len(sys.argv) > 1 else "v1_6_fixed"
sys.argv = sys.argv[:1]                                   # phase20 reads sys.argv at import
import phase19_real_patterns as P19
import phase20_synth_checks as P20


def load(ver):
    src = SYN / ver
    P = pd.read_parquet(src / "persons.parquet"); D = pd.read_parquet(src / "daily.parquet"); R = pd.read_parquet(src / "truth.parquet")
    if "sex" not in P:
        P["sex"] = "female"
    for c in ["checkin_format", "presentation"]:
        if c not in P:
            P[c] = "full" if c == "checkin_format" else P.get(c, "none")
    D = D.drop(columns=[c for c in ["sex"] if c in D]).merge(P[["person_id", "sex", "adhd", "presentation", "checkin_format"]], on="person_id")
    D["date"] = pd.to_datetime(D["date"])
    D["badness"] = -D[ITEMS].mean(axis=1)
    return P, D, R


def person_stats(d, col, min_n=20):
    per = []
    for pid, g in d.groupby("person_id"):
        x = g[col].astype(float)
        if x.notna().sum() < min_n or x.std() == 0:
            continue
        per.append({"mean": x.mean(), "sd": x.std(), "lag1": P19.ac(x, 1)})
    if len(per) < 5:
        return {}
    Q = pd.DataFrame(per)
    return {"people": len(Q), "mean_of_person_means": Q["mean"].mean(), "sd_between_people": Q["mean"].std(),
            "median_within_sd": Q["sd"].median(), "median_lag1_autocorr": Q["lag1"].median()}


def day_smd(a, b):
    a, b = a.dropna(), b.dropna()
    sp = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / sp)


def icc_days(d, col):
    s = person_stats(d, col)
    return s["sd_between_people"] ** 2 / (s["sd_between_people"] ** 2 + s["median_within_sd"] ** 2) if s else np.nan


def run(ver):
    P, D, R = load(ver)
    out = {}
    # 1. signals by sex (phase 19/20 code; shared() keeps the phase 19 column names)
    rows = []
    for sx, g in D.groupby("sex"):
        d = P20.shared(g); d["weekend"] = g.is_weekend.astype(float).values
        S = pd.DataFrame(P19.signal_stats(f"{ver}:{sx}", d))
        S["vs_real"] = S.apply(P20.verdict, axis=1)
        rows.append(S)
    S = pd.concat(rows).round(3); S.to_csv(RES / f"step3c_realism_{ver}_signals.csv", index=False)
    out["signals_off"] = int(S.vs_real.str.contains("OFF").sum()); out["signals_checked"] = int((S.vs_real != "").sum())
    # 2. sex vs real aggregates (OpenMHC)
    agg = json.load(open(RES / "step3a_aggregates.json"))
    real = {"rhr": ("openmhc_hourly", "rhr"), "hrv_sdnn": ("openmhc_hourly", "hrv_sdnn"), "sleep_min": ("openmhc_hourly", "sleep_min"),
            "steps": ("openmhc_hourly", "steps"), "resp_rate": ("watch", "resp_rate"), "walking_hr": ("watch", "walking_hr"),
            "stand_time": ("watch", "stand_time")}
    rows = []
    for col, (src, key) in real.items():
        if col not in D:
            continue
        for sx in ["female", "male"]:
            g = D[D.sex == sx]
            if g.empty:
                continue
            s = person_stats(g, col)
            r = agg["openmhc_daily_watch"][sx][key] if src == "watch" else agg["by_dataset"]["openmhc_hourly"][sx][key]
            for k in ["mean_of_person_means", "sd_between_people", "median_within_sd", "median_lag1_autocorr"]:
                rows.append({"signal": col, "sex": sx, "stat": k, "synthetic": s.get(k), "real_openmhc": r[k]})
    X = pd.DataFrame(rows).round(3); X.to_csv(RES / f"step3c_realism_{ver}_sex.csv", index=False)
    # 3. paper targets built into v1.6
    T = []
    def t(name, value, target, source, note=""):
        T.append({"check": name, "synthetic": round(float(value), 3) if value is not None and np.isfinite(value) else None,
                  "target": target, "source": source, "note": note})
    na, ad = D[D.adhd == 0], D[D.adhd == 1]
    if "sleep_latency_min" in D:
        t("sleep latency, no ADHD, mean (min)", na.sleep_latency_min.mean(), 17, "Robbins 2024 Table 4 (Apple Watch)")
        t("sleep latency, ADHD minus no ADHD (min)", ad.sleep_latency_min.mean() - na.sleep_latency_min.mean(), 20.8, "Diaz-Roman 2018 SMD 0.80 x 26")
        t("wake-ups, no ADHD, mean", na.wakeups.mean(), 1.9, "Saeb 2024 Table 3 (Verily watch)")
        t("wake-ups, no ADHD, SD", na.wakeups.std(), 2.3, "Saeb 2024 Table 3")
        s = person_stats(D, "noise_dba")
        t("noise, mean of person means (dBA)", s["mean_of_person_means"], 71.9, "Apple Hearing Study 2020")
        t("noise, SD between people (dB)", s["sd_between_people"], 6.0, "Jorgensen 2025")
        t("noise, ICC", icc_days(D, "noise_dba"), "0.25 fixed / 0.25-0.5 random", "Jorgensen 2025; Flamme 2012")
        t("reminder delay, no ADHD, median (min)", na.reminder_response_min.median(), "30 fixed / 15-60 random", "Assume")
        t("reminder delay, ADHD / no ADHD, mean ratio", ad.reminder_response_min.mean() / na.reminder_response_min.mean(), 1.64, "Sankesara 2025 Table 3")
        full = D[D.checkin_format == "full"]; fw = full[full.sex == "female"]
        nb = fw[fw.adhd == 0].restless_impulsive.dropna()
        t("restless, ADHD vs no ADHD, gap / no-ADHD SD (women, full format)",
          (fw[fw.adhd == 1].restless_impulsive.mean() - nb.mean()) / nb.std(), 0.96,
          "Adler 2019 Table 3 (our d: gap / no-ADHD SD)", "same definition as the target")
        t("restless, combined vs inattentive-only, day-level SMD",
          day_smd(full[full.presentation == "combined"].restless_impulsive, full[full.presentation == "inattentive"].restless_impulsive), 1.53,
          "Corominas-Roso 2015 Table 2 (our SD)", "ratings attenuate")
        t("restless, ICC (women without ADHD, full format)", icc_days(fw[fw.adhd == 0], "restless_impulsive"), 0.10, "Roberts 2018")
        fm = full[full.sex == "male"]
        t("restless, men vs women without ADHD, day-level SMD",
          day_smd(fm[fm.adhd == 0].restless_impulsive, fw[fw.adhd == 0].restless_impulsive), 0.47, "Oerbeck 2019 Table 2")
        t("sensory overload, ADHD vs no ADHD, day-level SMD (women, full format)",
          day_smd(fw[fw.adhd == 1].sensory_overload, fw[fw.adhd == 0].sensory_overload), 1.17, "Jurek 2025", "ratings attenuate")
        for col, tgt in [("sleep_min", 1.34), ("sleep_onset_h", 1.19), ("sleep_eff", 1.15)]:
            a_, b_ = person_stats(D[D.adhd == 1], col), person_stats(D[D.adhd == 0], col)
            t(f"ADHD night-to-night spread ratio, {col}", a_["median_within_sd"] / b_["median_within_sd"], tgt, "Denyer 2025 Table 4",
              "watch measurement error dilutes the ratio")
        m = D.merge(R[["person_id", "day", "illness"]], on=["person_id", "day"])
        z = m.groupby("person_id").resp_rate.transform(lambda x: (x - x.mean()) / (x.std() or 1))
        t("respiratory rate on illness days, mean z", z[m.illness == 1].mean(), "about +0.4 to +0.7", "Natarajan 2021 d +0.70 (days -1..+5; our flag covers -2..+7)")
        fs = P.checkin_format.value_counts(normalize=True)
        t("check-in format share full / coarse / single", fs.get("full", 0), "0.70 / 0.20 / 0.10", "Design", f"coarse {fs.get('coarse', 0):.3f}, single {fs.get('single', 0):.3f}")
    t("check-in rate (share of days)", D.checked_in.mean(), "0.59-0.75", "Ours (real datasets)")
    TT = pd.DataFrame(T); TT.to_csv(RES / f"step3c_realism_{ver}_targets.csv", index=False)
    # 4. within-person same-day links
    d = P20.shared(D[D.sex == "female"])
    for c in ["restless_impulsive", "sensory_overload", "noise_dba", "sleep_latency_min", "wakeups", "resp_rate", "walking_hr", "stand_time", "reminder_response_min"]:
        if c in D:
            d[c] = D.loc[D.sex == "female", c].values
    C = pd.DataFrame(P19.corr_stats(ver, d))
    extra = [("sensory_overload", "noise_dba"), ("badness", "restless_impulsive"), ("badness", "sensory_overload"),
             ("badness", "sleep_latency_min"), ("badness", "reminder_response_min"), ("resp_rate", "rhr"), ("walking_hr", "rhr")]
    for a, b in extra:
        if a in d and b in d:
            r = []
            for pid, g in d.groupby("person_id"):
                v = g[[a, b]].dropna()
                if len(v) >= 20 and v[a].nunique() > 2 and v[b].nunique() > 2:
                    rr = v[a].corr(v[b], method="spearman")
                    if np.isfinite(rr):
                        r.append(rr)
            if len(r) >= 5:
                C = pd.concat([C, pd.DataFrame([{"dataset": ver, "pair": f"{a}~{b}", "people": len(r), "median_r": np.median(r),
                                                   "share_positive": np.mean(np.array(r) > 0)}])])
    C = C.round(3); C.to_csv(RES / f"step3c_realism_{ver}_corr.csv", index=False)
    out["max_abs_median_r"] = float(C.median_r.abs().max())
    # 5. cycle shifts (naturally cycling women)
    m = D.merge(R[["person_id", "day", "cycle_phase"]], on=["person_id", "day"])
    nat = P.loc[P.contraception.isin(["none", "copper_iud"]), "person_id"]
    rows = []
    for pid, g in m[m.person_id.isin(nat)].groupby("person_id"):
        lut, rest = g[g.cycle_phase == "luteal"], g[g.cycle_phase.isin(["follicular", "menstrual", "ovulatory"])]
        rows.append({"rhr": lut.rhr.mean() - rest.rhr.mean(), "hrv": lut.hrv_sdnn.mean() - rest.hrv_sdnn.mean(),
                     "temp": lut.wrist_temp_delta.mean() - rest.wrist_temp_delta.mean()})
    Cy = pd.DataFrame(rows)
    out["cycle"] = {k: {"median_diff": round(float(Cy[k].median()), 3), "share_positive": round(float((Cy[k] > 0).mean()), 3)} for k in Cy}
    # 6. behaviour
    B = pd.DataFrame([P19.behaviour(ver, P20.shared(D[D.sex == "female"]))]).round(3)
    B.to_csv(RES / f"step3c_realism_{ver}_behaviour.csv", index=False)
    (RES / f"step3c_realism_{ver}.json").write_text(json.dumps(out, indent=1))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20); pd.set_option("display.max_colwidth", 60)
    print(json.dumps(out)); print(TT.to_string(index=False))


def summary():
    rows = []
    for ver in ["v1_5", "v1_6_fixed", "v1_6_random"]:
        f = RES / f"step3c_realism_{ver}_targets.csv"
        if f.exists():
            x = pd.read_csv(f); x.insert(0, "version", ver); rows.append(x)
    S = pd.concat(rows); S.to_csv(RES / "step3c_realism_summary.csv", index=False)
    print(S.pivot_table(index="check", columns="version", values="synthetic", aggfunc="first").to_string())


if __name__ == "__main__":
    summary() if ARG == "summary" else run(ARG)
