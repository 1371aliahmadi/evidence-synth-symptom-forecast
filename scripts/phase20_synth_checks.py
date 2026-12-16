"""Phase 20: realism checks of the synthetic data (bw/synth, v1) against our real-data patterns and findings.

1. Signal statistics, same code as phase 19 (levels, spreads, day-to-day r, weekend, missing) -> compared with the real
   ranges measured on PMData, LifeSnaps, OpenMHC, IFH Affect, fem-state (spec section 6).
2. Within-person same-day links (rating ~ steps, sleep, RHR, HRV; RHR ~ HRV).
3. Check-in behaviour (rate, copy-yesterday, skip after hard days).
4. Cycle shifts (luteal vs rest, per naturally cycling woman) vs fem-state (+2.5 bpm, HRV lower, temperature higher).
5. Forecast of a harder tomorrow with the phase 14 code (watch only / check-in only / both), validation women only:
   must be close to real (watch 0.46-0.52, check-in 0.57-0.81).
6. Personal cycle-pattern test (bw/cycle_pattern.py): found in true responders vs non-responders.
Usage: python scripts/phase20_synth_checks.py [data/synthetic/v1]
Outputs: reports/results/phase20_synth_checks_*.csv. All inputs are SYNTHETIC.
"""
import sys, json, warnings
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
from bw.config import DATA_OUT, RES
from bw import cycle_pattern as CP
import phase19_real_patterns as P19

warnings.filterwarnings("ignore")
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "data/synthetic" / "v1"
ITEMS = ["mood", "calm", "energy", "focus", "task_start"]
REAL = {  # spec section 6.1: [low, high] across our real datasets
    "rhr": {"within_sd": (2.2, 4.7), "lag1": (0.45, 0.87), "between_sd": (6.0, 7.8), "lag7": (0.14, 0.35)},
    "hrv": {"within_sd": (8, 11), "lag1": (0.17, 0.42), "between_sd": (18, 30), "lag7": (0.08, 0.19)},
    "sleep_min": {"within_sd": (67, 90), "lag1": (-0.08, 0.13), "between_sd": (32, 64), "weekend_sd": (0.08, 0.31), "lag7": (0.06, 0.14)},
    "sleep_onset_h": {"within_sd": (1.4, 1.45), "lag1": (0.16, 0.29), "between_sd": (1.2, 1.7), "weekend_sd": (0.11, 0.67), "lag7": (0.14, 0.24)},
    "sleep_eff": {"within_sd": (2.5, 5.1), "lag1": (0.02, 0.11), "lag7": (0.02, 0.07)},
    "steps": {"within_sd": (2800, 4700), "lag1": (0.09, 0.34), "between_sd": (3000, 4000), "lag7": (0.09, 0.26)},
    "temp_night": {"within_sd": (0.27, 0.63), "lag1": (0.16, 0.30), "lag7": (0.05, 0.12)},
    "badness": {"lag1": (0.11, 0.24), "weekend_sd": (-0.22, -0.04), "missing": (0.25, 0.41), "lag7": (-0.02, 0.11)},
}


def load():
    P = pd.read_parquet(SRC / "persons.parquet"); D = pd.read_parquet(SRC / "daily.parquet"); R = pd.read_parquet(SRC / "truth.parquet")
    D["date"] = pd.to_datetime(D["date"])
    D["badness"] = -D[ITEMS].mean(axis=1)
    return P, D, R


def shared(D):
    return pd.DataFrame({"dataset": "synth", "person_id": D.person_id, "date": D.date, "sex": "F", "rhr": D.rhr, "hrv": D.hrv_sdnn,
                         "hrv_type": "SDNN", "sleep_min": D.sleep_min, "sleep_onset_h": D.sleep_onset_h, "sleep_eff": D.sleep_eff,
                         "steps": D.steps, "active_min": D.active_min, "sedentary_min": D.sedentary_min, "temp_night": D.wrist_temp_delta,
                         "temp_var": np.nan, "badness": D.badness})


def verdict(row):
    lim = REAL.get(row["signal"], {})
    out = []
    for k, (lo, hi) in lim.items():
        x = row.get(k)
        if x is None or pd.isna(x):
            continue
        pad = 0.15 * max(abs(lo), abs(hi), 1e-9)
        out.append(f"{k} {'ok' if lo - pad <= x <= hi + pad else 'OFF'}")
    return "; ".join(out)


if __name__ == "__main__":
    P, D, R = load()
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    # 1-3: phase 19 statistics on synthetic data
    d = shared(D).rename(columns={}); d["weekend"] = D.is_weekend.astype(float)
    S = pd.DataFrame(P19.signal_stats("synth", d)).round(3)
    S["vs_real"] = S.apply(verdict, axis=1)
    C = pd.DataFrame(P19.corr_stats("synth", d)).round(3)
    B = pd.DataFrame([P19.behaviour("synth", d)])
    S.to_csv(RES / "phase20_synth_checks_signals.csv", index=False); C.to_csv(RES / "phase20_synth_checks_corr.csv", index=False)
    B.to_csv(RES / "phase20_synth_checks_behaviour.csv", index=False)
    print(S.to_string(index=False)); print(C.to_string(index=False)); print(B.to_string(index=False))
    # 4: cycle shifts
    m = D.merge(R[["person_id", "day", "cycle_phase"]], on=["person_id", "day"])
    nat = P.loc[P.contraception.isin(["none", "copper_iud"]), "person_id"]
    rows = []
    for pid, g in m[m.person_id.isin(nat)].groupby("person_id"):
        lut, rest = g[g.cycle_phase == "luteal"], g[g.cycle_phase.isin(["follicular", "menstrual", "ovulatory"])]
        rows.append({"rhr": lut.rhr.mean() - rest.rhr.mean(), "hrv": lut.hrv_sdnn.mean() - rest.hrv_sdnn.mean(),
                     "temp": lut.wrist_temp_delta.mean() - rest.wrist_temp_delta.mean(), "mood": (lut.badness.mean() - rest.badness.mean()) / (g.badness.std() or 1)})
    Cy = pd.DataFrame(rows)
    cyc = {k: {"median_diff": round(float(Cy[k].median()), 3), "share_positive": round(float((Cy[k] > 0).mean()), 3)} for k in Cy}
    print("cycle (luteal minus rest, natural cycles):", json.dumps(cyc))
    # 5: forecast with the phase 14 code on the validation women (W1401-W1700)
    val = [f"W{i:04d}" for i in range(1401, 1701)]
    shared(D[D.person_id.isin(val)]).to_parquet(DATA_OUT / "daily_synth.parquet", index=False)
    import phase14_ablation as P14
    F = pd.DataFrame(P14.run_phase4_dataset("synth"))
    F = F[F.target == "harder day tomorrow"]
    F.to_csv(RES / "phase20_synth_checks_forecast.csv", index=False)
    print(F[["labels", "model", "people", "pp_auroc_median", "ci95", "brier_skill_vs_own_rate"]].to_string(index=False))
    # 6: personal cycle-pattern test on 200 naturally cycling validation women
    pat = []
    for pid in [p for p in val if p in set(nat)][:200]:
        g = D[D.person_id == pid].sort_values("day"); t = R[R.person_id == pid].sort_values("day")
        starts = list(g.date[t.cycle_day.values == 1])
        if len(starts) < 3:
            continue
        r = CP.personal_pattern(pd.Series(g.badness.values), CP.cycle_frame(pd.Series(g.date.values), starts), n_perm=500)
        pr = P.set_index("person_id").loc[pid]
        if r.get("available"):
            pat.append({"responder": int(pr.cyclical_responder), "pmdd": int(pr.pmdd), "true_window": pr.responder_window, "effect": pr.responder_effect_sd,
                        "found": r["pattern_found"], "found_window": r.get("hardest_window")})
    Pt = pd.DataFrame(pat)
    map_w = {"period_1_3": "period days 1-3", "week_before": "the week before your period", "days_4_8": "days 4-8 of your cycle"}
    res = {"tested": len(Pt), "found_in_responders": round(float(Pt[Pt.responder == 1].found.mean()), 3), "responders": int((Pt.responder == 1).sum()),
           "found_in_non_responders": round(float(Pt[Pt.responder == 0].found.mean()), 3), "non_responders": int((Pt.responder == 0).sum()),
           "found_in_non_responders_without_pmdd": round(float(Pt[(Pt.responder == 0) & (Pt.pmdd == 0)].found.mean()), 3),
           "non_responders_without_pmdd": int(((Pt.responder == 0) & (Pt.pmdd == 0)).sum()),
           "right_window_when_found": round(float((Pt[(Pt.responder == 1) & Pt.found].true_window.map(map_w) == Pt[(Pt.responder == 1) & Pt.found].found_window).mean()), 3)}
    print("cycle pattern test:", res)
    (RES / "phase20_synth_checks_cycle.json").write_text(json.dumps({"cycle_shifts": cyc, "pattern_test": res}, indent=1))
