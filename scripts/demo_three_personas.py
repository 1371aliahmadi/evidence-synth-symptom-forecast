"""Three IMAGINARY people run through the engine (bw/engine.py), at 2 weeks and at 8 weeks. All data SIMULATED.

Personas (every number below is an assumption chosen for illustration, not a measurement):
  A "Lena", 29, ADHD, stimulant dose increased on day 31: short, irregular sleep (6.1 h, bedtime spread 1.3 h),
    resting HR 64 bpm, +6 bpm after the dose increase; low and variable focus / task-start check-ins;
    ASRS 52, WURS 60, 6-question screener 5 marks; tap test with more errors and uneven speed. No cycle log.
  B "Mia", 31, no ADHD: regular sleep (7.4 h, spread 0.4 h), resting HR 58, stable check-ins; ASRS 22, WURS 18,
    screener 1 mark; tap test with few errors. Logs periods, no cycle effect on mood.
  C "Sara", 27, ADHD and a strong premenstrual pattern: periods every 28 days, first logged start on day 4;
    second half of the cycle +2.5 bpm resting HR, -4.6 ms HRV, +0.14 °C (fem-state medians), mood / calm / focus
    clearly worse in the 6 days before each period; ASRS 47, WURS 55, screener 4 marks.
Output: reports/results/demo_three_personas_SIMULATED.json (engine results at day 14, 56 and 84 + LLM prompts) and
reports/llm_compare/P1-P3 (anonymised raw input: daily CSV + inputs JSON) for the LLM comparison.
Usage: python scripts/demo_three_personas.py
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from bw.engine import run_engine, build_llm_prompt
from bw.config import RES

DAYS = 84
dates = pd.date_range("2026-10-01", periods=DAYS)


def make(kind, seed):
    rng = np.random.default_rng(seed); n = DAYS; t = np.arange(n)
    d = pd.DataFrame({"date": dates})
    if kind == "A":
        dose = t >= 30
        d["sleep_min"] = rng.normal(366, 55, n); d["sleep_onset_h"] = rng.normal(1.2, 1.3, n)
        d["rhr"] = 64 + 6 * dose + rng.normal(0, 1.8, n); d["hrv"] = rng.normal(38, 7, n)
        d["steps"] = np.maximum(0, rng.normal(8200, 3600, n))
        for c, m, s in [("mood", 3.0, 0.9), ("calm", 2.7, 0.9), ("energy", 2.5, 0.9), ("focus", 2.1, 0.9), ("task_start", 2.0, 0.9)]:
            d[c] = np.clip(np.round(rng.normal(m, s, n)), 1, 5)
        user = {"age": 29, "sex": "Female", "dose_change_date": str(dates[30].date()), "asrs6": 5, "asrs18": 52, "wurs": 60,
                "taps": [{"finished_at": "2026-10-10T19:00", "commission_errors": 4, "nogo_trials": 8, "omission_errors": 6,
                          "go_trials": 64, "mean_rt_ms": 341, "rt_sd_ms": 121}]}
    elif kind == "B":
        cyc = (t + 10) % 29
        d["sleep_min"] = rng.normal(444, 25, n); d["sleep_onset_h"] = rng.normal(-0.5, 0.4, n)
        d["rhr"] = 58 + 1.0 * (cyc >= 15) + rng.normal(0, 1.4, n); d["hrv"] = rng.normal(52, 6, n)
        d["temp_night"] = 0.12 * (cyc >= 15) + rng.normal(0, 0.1, n)
        d["steps"] = np.maximum(0, rng.normal(9500, 2000, n)); d["menstruating"] = (cyc <= 4).astype(float)
        for c in ["mood", "calm", "energy", "focus", "task_start"]:
            d[c] = np.clip(np.round(rng.normal(4.0, 0.6, n)), 1, 5)
        user = {"age": 31, "sex": "Female", "asrs6": 1, "asrs18": 22, "wurs": 18,
                "taps": [{"finished_at": "2026-10-10T19:00", "commission_errors": 1, "nogo_trials": 8, "omission_errors": 1,
                          "go_trials": 64, "mean_rt_ms": 362, "rt_sd_ms": 58}]}
    else:
        cyc = (t + 25) % 28                                     # day index 3 = cycle day 1
        lut = cyc >= 14; pre = cyc >= 22
        d["sleep_min"] = rng.normal(400, 45, n) - 30 * pre; d["sleep_onset_h"] = rng.normal(0.6, 0.9, n)
        d["rhr"] = 61 + 2.5 * lut + rng.normal(0, 1.5, n); d["hrv"] = 44 - 4.6 * lut + rng.normal(0, 6, n)
        d["temp_night"] = 0.14 * lut + rng.normal(0, 0.1, n)
        d["steps"] = np.maximum(0, rng.normal(7600, 2600, n)); d["menstruating"] = (cyc <= 4).astype(float)
        for c, dip in [("mood", 1.8), ("calm", 1.6), ("energy", 1.0), ("focus", 1.5), ("task_start", 1.2)]:
            d[c] = np.clip(np.round(3.6 - dip * pre + rng.normal(0, 0.6, n)), 1, 5)
        user = {"age": 27, "sex": "Female", "asrs6": 4, "asrs18": 47, "wurs": 55}
    return d, user


if __name__ == "__main__":
    out = {"note": "SIMULATED people; every input is an assumption. Engine outputs are what the app would receive."}
    for kind, label, seed in [("A", "Lena (ADHD)", 1), ("B", "Mia (no ADHD)", 2), ("C", "Sara (ADHD + strong cycle pattern)", 3)]:
        d, user = make(kind, seed)
        out[label] = {}
        for day in (14, 56, 84):
            u = dict(user)
            if u.get("dose_change_date") and pd.Timestamp(u["dose_change_date"]) > dates[day - 1]:
                u.pop("dose_change_date")
            r = run_engine(d.iloc[:day], u)
            out[label][f"day_{day}"] = r
        out[label]["llm_prompt_day_14"] = build_llm_prompt(out[label]["day_14"], label.split(" ")[0])
    LC = RES.parent / "llm_compare"; LC.mkdir(exist_ok=True)
    for pid, (kind, seed) in {"P1": ("A", 1), "P2": ("B", 2), "P3": ("C", 3)}.items():
        d, user = make(kind, seed)
        d.round(2).to_csv(LC / f"{pid}_daily.csv", index=False)
        (LC / f"{pid}_inputs.json").write_text(json.dumps(user, indent=1))
        (LC / f"{pid}_engine_day84.json").write_text(json.dumps(run_engine(d, user), default=str, indent=1))
    (RES / "demo_three_personas_SIMULATED.json").write_text(json.dumps(out, default=str, indent=1))
    for label in [k for k in out if k != "note"]:
        for day in ("day_14", "day_56", "day_84"):
            r = out[label][day]
            print(f"\n===== {label} · {day}")
            print("baseline:", {k: (v["today"], v["usual"], v["label"], v.get("label_cycle_adjusted")) for k, v in r["baseline"]["signals"].items()},
                  "bedtime spread", r["baseline"].get("bedtime_spread_7d_h"))
            print("cycle:", json.dumps(r["cycle"], default=str))
            print("outlook:", json.dumps(r["outlook"], default=str))
            s = r["screening"]
            print("screening:", s.get("asrs6"), (s.get("model") or {}).get("p_clinic_referrals"), [(x["score"], x["value"], x["where"]) for x in (s.get("model") or {}).get("reasons", [])], s.get("tap_tests", {}).get("count"))
            h = r["health_check"]
            print("flags:", [(f["condition"], f["level"], f["reasons"][0][:110]) for f in h["flags"]])
            print("waiting:", h["waiting"], "| models:", h["condition_models"])
