"""Brain Weather engine (phase-1 handoff): one call turns a person's daily data + her inputs into everything the app shows.

    result = run_engine(daily, user)

daily : one row per day, columns as in app/health_import.py (any may be missing):
        date, rhr, hrv, sleep_min, sleep_onset_h, steps, active_min, temp_night, walk_hr, stand_h, resp_rate,
        menstruating (0/1), check-in items mood, calm, energy, focus, task_start (1 = bad ... 5 = good);
        optional v1.6 context items: hard_self (1/0), overwhelm (1 very ... 5 not at all), pain (0/1/2), caffeine (0/1/2)
user  : dict with optional keys: age, sex ('Female'/'Male'), dose_change_date, asrs6 (0-6), asrs18 (0-72),
        wurs (0-100), prior (share with ADHD in the comparison group, 0-1), taps (list of tap-test results),
        stroop (list of colour-word test results),
        events ({'irregular_rhythm': n, 'high_hr': n})

Every component says whether it is available yet and, if not, what it is waiting for. Nothing here is a diagnosis.
Evidence for each component: FULL_PROJECT_REPORT_v1_4.md (A2-A17) and the doc "Brain Weather: what we did".
build_llm_prompt(result) turns the result into a prompt for an LLM that only rephrases it (adds no facts).
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from . import flags as F
from . import cycle_pattern as CP

ROOT = Path(__file__).resolve().parents[1]
FLAG_MODEL = ROOT / "models" / "flags_openmhc.joblib"
SCREEN_MODEL = ROOT / "models" / "screening_hyperaktiv.joblib"
SIGNALS = {"sleep_min": ("Sleep", "h", 1 / 60, "{:.1f}"), "rhr": ("Resting heart rate", "bpm", 1, "{:.0f}"),
           "hrv": ("Heart rate variability", "ms", 1, "{:.0f}"), "steps": ("Steps", "", 1, "{:,.0f}"),
           "temp_night": ("Wrist temperature change", "°C", 1, "{:+.2f}"), "sleep_onset_h": ("Bedtime (hours after midnight)", "h", 1, "{:+.1f}")}
ITEMS = ["mood", "calm", "energy", "focus", "task_start"]
SIG = {"RestingHeartRate": "rhr", "HeartRateVariabilitySDNN": "hrv", "WalkingHeartRateAverage": "walk_hr",
       "StandTime": "stand_h", "RespiratoryRate": "resp_rate"}


def _na(why):
    return {"available": False, "waiting_for": why}


def _label(z):
    return ("much higher than usual" if z >= 2 else "higher than usual" if z >= 1 else
            "much lower than usual" if z <= -2 else "lower than usual" if z <= -1 else "as usual")


# ----------------------------------------------------------------------------- 1. personal baseline
def baseline(d):
    """Today vs her previous 28 days (needs 7). Her normal settles in about 2 weeks (OpenMHC, 1,195 users)."""
    out = {"days_of_data": int(len(d)), "settled": len(d) >= 14, "signals": {}}
    for col, (nice, unit, k, fmt) in SIGNALS.items():
        if col not in d or d[col].notna().sum() < 8:
            continue
        s = d[col]; today = s.iloc[-1]; prev = s.iloc[:-1].tail(28).dropna()
        if pd.isna(today) or len(prev) < 7:
            continue
        sd = prev.std()
        z = (today - prev.mean()) / sd if sd and sd > 0 else 0.0
        out["signals"][col] = {"name": nice, "today": round(float(today * k), 2), "usual": round(float(prev.mean() * k), 2),
                               "unit": unit, "z": round(float(z), 2), "sd": float(sd) if sd else None, "label": _label(z)}
    if "sleep_onset_h" in d and d["sleep_onset_h"].tail(7).notna().sum() >= 5:
        out["bedtime_spread_7d_h"] = round(float(d["sleep_onset_h"].tail(7).std()), 2)
    return out


# ----------------------------------------------------------------------------- 2. cycle
def cycle(d):
    """Cycle day from her period log; her own usual RHR / HRV / temperature per cycle half once 2+ starts are logged
    (fem-state: +2.5 bpm, -4.6 ms, +0.14 °C in the second half for the typical woman)."""
    if "menstruating" not in d or not d["menstruating"].eq(1).any():
        return _na("period log (no bleeding days logged)")
    starts = F.period_starts(d)
    out = {"available": True, "period_starts_logged": len(starts),
           "cycle_day_today": int((d["date"].iloc[-1] - starts[-1]).days + 1) if starts else None}
    if len(starts) < 2:
        out["cycle_halves"] = _na("2 logged period starts (to know her cycle length)")
        return out
    L = float(np.mean([(b - a).days for a, b in zip(starts[:-1], starts[1:])]))
    last_start = d["date"].where(d["date"].isin(starts)).ffill()
    cday = (d["date"] - last_start).dt.days + 1
    half = pd.Series(np.where(cday > L - 14, "second", "first"), index=d.index).where(cday.notna())
    past = (d["date"] < starts[-1]) & cday.notna()
    out.update({"average_cycle_length": round(L, 1), "half_today": half.iloc[-1]})
    adj = {}
    for col in ["rhr", "hrv", "temp_night"]:
        if col in d:
            a, b = d.loc[past & (half == "first"), col].dropna(), d.loc[past & (half == "second"), col].dropna()
            if len(a) >= 8 and len(b) >= 8:
                adj[col] = {"usual_first_half": round(float(a.tail(60).mean()), 2), "usual_second_half": round(float(b.tail(60).mean()), 2)}
    out["cycle_halves"] = {"available": bool(adj), **adj} if adj else _na("8+ days in each cycle half from a completed cycle")
    return out


def cycle_pattern(d):
    """Her own harder cycle days from her check-ins (bw/cycle_pattern.py, phase 17); silent unless her data shows one."""
    if "menstruating" not in d or not d["menstruating"].eq(1).any():
        return _na("period log (no bleeding days logged)")
    have = [c for c in ITEMS if c in d]
    if not have:
        return _na("daily check-ins")
    score = -d[have].mean(axis=1)                       # higher = worse
    return CP.personal_pattern(score, CP.cycle_frame(d["date"], F.period_starts(d)))


CONTEXT = {"pain": ("pain (mild or strong)", lambda s: s >= 1), "caffeine": ("3+ caffeine drinks", lambda s: s >= 2),
           "overwhelm": ("feeling overwhelmed (1-2 of 5)", lambda s: s <= 2),
           "menstruating": ("a period day", lambda s: s == 1)}


def context_links(d, min_days=8):
    """Descriptive only: how often each context item came with her harder days vs her other days. Harder day = her own
    'harder than usual' answer when she has given it 8+ times as yes, else her worst 20% check-in days. Not a cause."""
    if "hard_self" in d and (d["hard_self"] == 1).sum() >= min_days and (d["hard_self"] == 0).sum() >= min_days:
        hard, src = d["hard_self"], "your own 'harder than usual' answers"
    else:
        have = [c for c in ITEMS if c in d]
        if not have:
            return _na("daily check-ins")
        b = -d[have].mean(axis=1)
        if b.notna().sum() < 5 * min_days:
            return _na(f"{5 * min_days} check-ins (has {int(b.notna().sum())})")
        hard, src = (b >= b.quantile(0.8)).astype(float).where(b.notna()), "your worst 20% of check-in days"
    if "sleep_min" in d and d["sleep_min"].notna().sum() >= 20:
        d = d.assign(short_sleep=(d["sleep_min"] < d["sleep_min"].median() - 60).astype(float).where(d["sleep_min"].notna()))
    ctx = dict(CONTEXT, short_sleep=("sleep 1 h+ below your usual", lambda s: s == 1))
    rows = {}
    for col, (nice, test) in ctx.items():
        if col not in d:
            continue
        v = d[[col]].assign(h=hard).dropna()
        a, b2 = v[v.h == 1], v[v.h == 0]
        if len(a) >= min_days and len(b2) >= min_days:
            rows[col] = {"name": nice, "share_on_harder_days": round(float(test(a[col]).mean()), 2),
                         "share_on_other_days": round(float(test(b2[col]).mean()), 2), "harder_days": int(len(a))}
    return {"available": bool(rows), "harder_day_definition": src, "items": rows,
            "note": "How often each came with your harder days. This shows what tends to come together, not what causes what."} \
        if rows else _na(f"{min_days}+ harder days and {min_days}+ other days with these answers")


# ----------------------------------------------------------------------------- 3. check-in outlook
def outlook(d):
    """No forecast model before 20 check-ins (our evaluation minimum). Before that: her check-in trend only.
    Evidence: the check-in carries next-day forecasts (0.57-0.61); the watch alone does not (0.46-0.52)."""
    have = [c for c in ITEMS if c in d]
    if not have:
        return _na("daily check-ins")
    score = d[have].mean(axis=1)                       # 1 = bad ... 5 = good
    n = int(score.notna().sum())
    out = {"available": True, "checkins": n}
    if n >= 7:
        out["last_7_days_mean"] = round(float(score.tail(7).mean()), 2)
        out["before_mean"] = round(float(score.iloc[:-7].mean()), 2) if score.iloc[:-7].notna().sum() >= 5 else None
        lows = {c: int((d[c].tail(7) <= 2).sum()) for c in have}
        out["low_days_last_7"] = lows
    out["forecast"] = _na(f"20 check-ins (has {n}); experimental even then") if n < 20 else \
        {"available": True, "note": "tomorrow/7-day outlook from the check-in model (experimental, AUROC 0.57-0.61 in research data)"}
    return out


# ----------------------------------------------------------------------------- 4. condition models (OpenMHC)
def condition_prob(d, key, age, sex):
    if not FLAG_MODEL.exists():
        return None, []
    m = joblib.load(FLAG_MODEL).get(key)
    last = d.tail(90); x, z, why = {}, {}, []
    for c in m["cols"]:
        if c == "age":
            x[c] = float(age) if age is not None else np.nan
        elif c == "male":
            x[c] = 1.0 if sex == "Male" else 0.0
        else:
            stat, name = c.split("_", 1); col = SIG.get(name)
            v = last[col].dropna() if col in last else pd.Series(dtype=float)
            x[c] = (v.median() if stat == "med" else v.quantile(0.75) - v.quantile(0.25)) if len(v) >= 14 else np.nan
        z[c] = ((m["median"][c] if pd.isna(x[c]) else x[c]) - m["mu"][c]) / m["sd"][c]
    p = 1 / (1 + np.exp(-(m["intercept"] + sum(m["coef"][c] * z[c] for c in m["cols"]))))
    for ctb, c in sorted(((m["coef"][c] * z[c], c) for c in m["cols"] if c not in ("age", "male") and pd.notna(x[c])), reverse=True)[:2]:
        if ctb >= 0.15:
            why.append(f"{c}: {x[c]:.1f} vs research average {m['mu'][c]:.1f}")
    return float(p), why


# ----------------------------------------------------------------------------- 5. screening
def screening(user):
    out = {}
    if user.get("asrs6") is not None:
        out["asrs6"] = {"marks": int(user["asrs6"]), "at_or_above_cutoff_4": int(user["asrs6"]) >= 4}
    if user.get("asrs18") and SCREEN_MODEL.exists():
        M = joblib.load(SCREEN_MODEL); wurs = user.get("wurs")
        m = M["asrs_wurs"] if wurs else M["asrs"]
        x = [user["asrs18"]] + ([wurs] if wurs else [])
        lo = m["intercept"] + sum(c * (v - mu) / sd for c, v, mu, sd in zip(m["coef"], x, m["mu"], m["sd"]))
        p = 1 / (1 + np.exp(-lo)); b = m["base_rate"]
        res = {"model": "ASRS + WURS" if wurs else "ASRS", "p_clinic_referrals": round(float(p), 3),
               "auroc": m["eval"]["auroc"], "n_trained": m["n"], "reasons": []}
        prior = user.get("prior")
        if prior:
            o = p / (1 - p) * (prior / (1 - prior)) / (b / (1 - b)); res["p_chosen_group"] = round(float(o / (1 + o)), 3); res["prior"] = prior
        for col, v in zip(m["cols"], x):
            g = m["groups"][col]
            where = "ADHD range" if v >= g["adhd_q25_med_q75"][0] else "between" if v > g["control_q25_med_q75"][2] else "non-ADHD range"
            res["reasons"].append({"score": col, "value": v, "where": where, "adhd_middle_half": g["adhd_q25_med_q75"][::2],
                                   "others_middle_half": g["control_q25_med_q75"][::2]})
        out["model"] = res
    if user.get("taps"):
        out["tap_tests"] = {"count": len(user["taps"]), "latest": user["taps"][-1], "note": "no norms yet; shown raw"}
    return out or _na("questionnaire totals or the 6-question screener")


# ----------------------------------------------------------------------------- 5b. attention tests vs her own days
PRACTICE_RUNS, MIN_BASELINE_RUNS = 3, 5
TEST_METRICS = {
    "taps": [("missed_taps_share", "missed taps", True, lambda t: t["omission_errors"] / max(t["go_trials"], 1)),
             ("pressed_on_3_share", "taps not held back on the 3", True, lambda t: t["commission_errors"] / max(t["nogo_trials"], 1)),
             ("speed_spread_ms", "unevenness of speed (SD)", True, lambda t: t["rt_sd_ms"])],
    "stroop": [("interference_ms", "slowing on mismatched words", True, lambda t: t["interference_ms"]),
               ("accuracy_mismatched", "accuracy on mismatched words", False, lambda t: t["accuracy_incongruent"])]}


def attention_tests(user):
    """Latest run of each optional test vs her own earlier runs (no population norms needed). The first 3 runs are
    practice (people improve just from repeating a task) and are left out; needs 5 more runs before comparing."""
    out = {}
    for key, metrics in TEST_METRICS.items():
        runs = [r for r in (user.get(key) or []) if r]
        n = len(runs)
        if n == 0:
            continue
        if n < PRACTICE_RUNS + MIN_BASELINE_RUNS + 1:
            out[key] = {"runs": n, **_na(f"{PRACTICE_RUNS} practice runs + {MIN_BASELINE_RUNS} more before a comparison "
                                         f"(has {n})")}
            continue
        base, today = runs[PRACTICE_RUNS:-1], runs[-1]
        res = {"runs": n, "available": True, "metrics": {}}
        for name, nice, higher_worse, f in metrics:
            try:
                vals = np.array([f(r) for r in base if f(r) is not None], float); v = f(today)
            except (KeyError, TypeError, ZeroDivisionError):
                continue
            if v is None or len(vals) < MIN_BASELINE_RUNS:
                continue
            sd = vals.std(ddof=1) or 1e-9; z = (v - vals.mean()) / sd
            worse = z >= 1 if higher_worse else z <= -1
            better = z <= -1 if higher_worse else z >= 1
            res["metrics"][name] = {"name": nice, "today": round(float(v), 3), "usual": round(float(vals.mean()), 3),
                                    "label": "worse than your usual" if worse else "better than your usual" if better else "as usual"}
        out[key] = res
    return out or _na("no attention tests done (optional)")


# ----------------------------------------------------------------------------- 6. flags
def health_flags(d, user):
    fl, waiting = [], []
    fl.append(F.pmdd_flag(d) if "menstruating" in d else None)
    starts = F.period_starts(d)
    if len(starts) >= 4:
        fl += F.cycle_flags([(b - a).days for a, b in zip(starts[:-1], starts[1:])], F.period_lengths(d))
    elif "menstruating" in d and d["menstruating"].eq(1).any():
        waiting.append(f"irregular-cycle check: 3 complete cycles (has {max(len(starts) - 1, 0)})")
    if user.get("dose_change_date") and "rhr" in d:
        r = F.med_change_flag(d.set_index("date")["rhr"], user["dose_change_date"])
        t = pd.Timestamp(user["dose_change_date"])
        if r is None and (d["date"].max() - t).days < 16:
            waiting.append("medication heart-rate check: 14 days before and 16 days after the dose change")
        fl.append(r)
    p_sleep, why_s = condition_prob(d, "sleep_disorder", user.get("age"), user.get("sex")) if len(d) >= 14 else (None, [])
    fl.append(F.sleep_flag(d, p_sleep, why_s))
    p_bp, why_b = condition_prob(d, "hypertension", user.get("age"), user.get("sex")) if len(d) >= 14 else (None, [])
    fl.append(F.bp_flag(None, p_bp, why_b))
    fl += F.mood_prompts(d)
    fl += F.device_flags(user.get("events", {}))
    if len(starts) < 3 and "menstruating" in d and d["menstruating"].eq(1).any():
        waiting.append("PMDD check: 2 cycles of check-ins")
    return {"flags": F.sort_flags(fl), "waiting": waiting,
            "condition_models": {"sleep_disorder_p": None if p_sleep is None else round(p_sleep, 3),
                                 "high_blood_pressure_p": None if p_bp is None else round(p_bp, 3)}}


# ----------------------------------------------------------------------------- the one call
def run_engine(daily: pd.DataFrame, user: dict | None = None) -> dict:
    user = user or {}
    d = daily.sort_values("date").reset_index(drop=True).copy()
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    base, cyc = baseline(d), cycle(d)
    halves = cyc.get("cycle_halves", {}) if cyc.get("available") else {}
    for col, sig in base["signals"].items():          # same comparison, but against her usual in this cycle half
        if halves.get("available") and col in halves and sig.get("sd"):
            exp = halves[col][f"usual_{cyc['half_today']}_half"]
            z = (sig["today"] - exp) / sig["sd"]
            sig.update({"usual_this_cycle_half": exp, "label_cycle_adjusted": _label(z)})
    return {"as_of": str(d["date"].iloc[-1].date()), "baseline": base, "cycle": cyc, "outlook": outlook(d),
            "cycle_pattern": cycle_pattern(d), "context_links": context_links(d),
            "screening": screening(user), "attention_tests": attention_tests(user), "health_check": health_flags(d, user),
            "disclaimer": "Research prototype. Suggestions to discuss with a doctor, not diagnoses."}


def build_llm_prompt(result: dict, name: str = "the user") -> str:
    """Prompt for the LLM layer: rephrase the engine result for the user; never add numbers, causes or diagnoses."""
    return ("You write a short, warm, plain-language daily summary for " + name + ", a woman using a research app.\n"
            "Rules: use ONLY facts in the JSON below; copy numbers exactly; do not diagnose or name conditions that are "
            "not listed as flags; say what is not available yet and why; end with at most two next steps taken from the "
            "JSON (next_step fields or waiting_for). Max 150 words. No medical advice beyond those next steps.\n\nJSON:\n"
            + json.dumps(result, default=str, indent=1))
