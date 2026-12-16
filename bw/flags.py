"""Health flags (v1.4 extension): 'worth checking with a doctor' suggestions with reasons and evidence level.

Not a diagnosis. Each flag states WHY it appeared and HOW STRONG the evidence is:
  'guideline'     a published clinical rule applied to her own data (transparent, no machine learning)
  'questionnaire' a validated questionnaire score with published accuracy
  'model'         a calibrated probability from a model trained and checked on research data (OpenMHC)
  'device'        an alert that her Apple Watch already produced (FDA-cleared features)

Sources (all verified, see FULL_PROJECT_REPORT_v1_4.md, section A13):
- C-PASS: Eisenlohr-Moul et al., Am J Psychiatry 2017 (174:51-59); code logic ported from the R package
  github.com/lasy/cpass (CC BY 4.0). PMDD needs prospective daily ratings in >= 2 cycles (DSM-5).
- Menstrual limits: FIGO 2018 (Munro et al., Int J Gynaecol Obstet 143:393-408): cycle 24-38 days, variation
  between shortest and longest cycle <= 7-9 days, bleeding <= 8 days.
- Home blood pressure: NICE NG136: home average >= 135/85 mmHg (stage 1), >= 150/95 (stage 2); >= 4 days.
- ADHD medication: NICE NG87 - monitor heart rate and blood pressure before and after each dose change;
  sustained resting tachycardia > 120 bpm needs action.
- Sleep: AASM/SRS consensus (Watson et al. 2015): adults should sleep >= 7 h per night regularly.
- PHQ-8 (Kroenke et al. 2009, J Affect Disord 114:163-173): >= 10 = likely current depression.
  GAD-7 (Spitzer et al. 2006, Arch Intern Med 166:1092-1097): >= 10 sensitivity 89%, specificity 82%.
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning, module=__name__)

LEVEL_ORDER = {"discuss soon": 0, "worth checking": 1, "keep an eye on": 2}


def flag(name, level, reasons, evidence, source, probability=None, next_step=None):
    return {"condition": name, "level": level, "reasons": reasons, "evidence": evidence, "source": source,
            "probability": probability, "next_step": next_step}


# ----------------------------------------------------------------------------------------------- C-PASS (PMDD)
DSM5_DOMAIN = {1: "DEPRESSION", 2: "DEPRESSION", 3: "DEPRESSION", 4: "ANXIETY", 5: "MOOD LABILITY",
               6: "MOOD LABILITY", 7: "ANGER", 8: "ANGER", 9: "INTEREST", 10: "CONCENTRATION", 11: "LETHARGY",
               12: "APPETITE", 13: "APPETITE", 14: "SLEEP", 15: "SLEEP", 16: "OVERWHELM", 17: "OVERWHELM",
               18: "PHYSICAL", 19: "PHYSICAL", 20: "PHYSICAL", 21: "PHYSICAL", 22: "INTERFERENCE",
               23: "INTERFERENCE", 24: "INTERFERENCE"}
CORE = {"DEPRESSION", "ANXIETY", "MOOD LABILITY", "ANGER"}


def cpass(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """C-PASS on DRSP-style ratings (1 = not at all ... 6 = extreme).
    data columns: subject, cycle, day (pre-menses -7..-1, post-menses 4..10), item (DRSP 1-24), drsp_score.
    Returns (cycle_level, subject_level) following the cpass R package (lasy/cpass, CPASS_function.R)."""
    d = data.copy()
    d["phase"] = np.where(d["day"].between(-7, -1), "pre", np.where(d["day"].between(4, 10), "post", None))
    d = d[d["phase"].notna()]
    d["domain"] = d["item"].map(DSM5_DOMAIN)
    # item level
    nobs = d.groupby(["subject", "cycle", "phase", "item"])["drsp_score"].apply(lambda s: s.notna().sum()).unstack("phase")
    nobs = nobs.reindex(columns=["pre", "post"]).fillna(0)
    it = pd.DataFrame({"at_least_n_obs": (nobs >= 4).sum(axis=1) >= 2})
    pre = d[d.phase == "pre"].groupby(["subject", "cycle", "item"])["drsp_score"]
    it["max_sev_pre"] = pre.max()
    it["n_days_high"] = pre.apply(lambda s: (s >= 4).sum())
    rng = d.groupby("subject")["drsp_score"].max() - 1
    m = d.groupby(["subject", "cycle", "item", "phase"])["drsp_score"].mean().unstack("phase")
    it["pct_change"] = (m["pre"] - m["post"]) / rng.reindex(m.index.get_level_values("subject")).values * 100
    post_max = d[d.phase == "post"].groupby(["subject", "cycle", "item"])["drsp_score"].max()
    it["max_sev_post"] = post_max.reindex(it.index).fillna(4)
    core_rule = (it["max_sev_pre"] >= 4) & (it["n_days_high"] >= 2) & (it["pct_change"] >= 30)
    it["pmdd_item"] = (core_rule & (it["max_sev_post"] < 4)).where(it["at_least_n_obs"])
    it["pme_item"] = core_rule.where(it["at_least_n_obs"])
    it = it.reset_index()
    it["domain"] = it["item"].map(DSM5_DOMAIN)
    # domain level (items 20, 22-24 excluded, as in the R package)
    dom = it[~it["item"].isin([20, 22, 23, 24])]
    agg = lambda s: np.nan if s.isna().all() else bool(s.fillna(False).astype(bool).any())
    dl = dom.groupby(["subject", "cycle", "domain"]).agg(pmdd=("pmdd_item", agg), pme=("pme_item", agg)).reset_index()
    # cycle inclusion: >= 4 days with >= 1 rated item in BOTH phases
    days = d[d["drsp_score"].notna()].groupby(["subject", "cycle", "phase"])["day"].nunique().unstack("phase")
    days = days.reindex(columns=["pre", "post"]).fillna(0)
    cyc = pd.DataFrame({"included": (days >= 4).all(axis=1)})
    core = dl[dl.domain.isin(CORE)].groupby(["subject", "cycle"])["pmdd"].agg(agg)
    cyc["core_emotional"] = core.reindex(cyc.index)
    cyc["n_domains_pmdd"] = dl.groupby(["subject", "cycle"])["pmdd"].apply(lambda s: s.fillna(False).astype(bool).sum()).reindex(cyc.index).fillna(0)
    cyc["n_domains_pme"] = dl.groupby(["subject", "cycle"])["pme"].apply(lambda s: s.fillna(False).astype(bool).sum()).reindex(cyc.index).fillna(0)
    cyc["DSM5_A"] = cyc["included"] & cyc["core_emotional"].fillna(False).astype(bool)
    cyc["DSM5_B"] = cyc["included"] & (cyc["n_domains_pmdd"] >= 5)
    cyc["PME"] = cyc["included"] & (cyc["n_domains_pme"] >= 5)
    cyc["diagnosis"] = np.select([cyc.DSM5_A & cyc.DSM5_B, cyc.DSM5_A, cyc.PME], ["PMDD", "MRMD", "PME"], "no diagnosis")
    cyc = cyc.reset_index()
    rows = []
    for s, c in cyc.groupby("subject"):
        n = int(c["included"].sum())
        r = {"subject": s, "Ncycles_tot": len(c), "Ncycles": n}
        if n > 1:
            inc = c[c.included]
            r.update(N_PMDD=int((inc.diagnosis == "PMDD").sum()), N_MRMD=int(inc.DSM5_A.sum()), N_PME=int(inc.PME.sum()))
            pm, mr, pe = r["N_PMDD"] / n, r["N_MRMD"] / n, r["N_PME"] / n
            r["dx"] = ("PMDD" if (r["N_PMDD"] >= 2 and pm >= 0.5) else "MRMD" if (r["N_MRMD"] >= 2 and mr >= 0.5)
                       else "PME" if (r["N_PME"] >= 2 and pe >= 0.5) else "no diagnosis")
        else:
            r.update(N_PMDD=np.nan, N_MRMD=np.nan, N_PME=np.nan, dx=None)
        rows.append(r)
    return cyc, pd.DataFrame(rows)


# app check-in (1-5, higher = better) -> DRSP-style item (1-6, higher = worse); only 5 of 24 DRSP items available
APP_TO_DRSP = {"mood": 1, "calm": 4, "focus": 10, "energy": 11, "task_start": 16}


def checkins_to_drsp(daily: pd.DataFrame) -> pd.DataFrame:
    """Daily check-ins + period starts -> C-PASS input (subject 'me'). Maps 1..5 (good) to 5..1 (DRSP-like)."""
    d = daily.sort_values("date").reset_index(drop=True)
    starts = period_starts(d)
    rows = []
    for i, st in enumerate(starts):
        for off in list(range(-7, 0)) + list(range(4, 11)):
            day = st + pd.Timedelta(days=off)
            v = d[d["date"] == day]
            if v.empty:
                continue
            cyc = i                                 # C-PASS: the week before AND days 4-10 after the same period start
            for col, item in APP_TO_DRSP.items():
                if col in v and pd.notna(v[col].iloc[0]):
                    rows.append({"subject": "me", "cycle": cyc, "day": off, "item": item, "drsp_score": 6 - float(v[col].iloc[0])})
    return pd.DataFrame(rows, columns=["subject", "cycle", "day", "item", "drsp_score"])


def pmdd_flag(daily: pd.DataFrame):
    x = checkins_to_drsp(daily)
    if x.empty:
        return None
    cyc, subj = cpass(x)
    if subj.empty or subj["Ncycles"].iloc[0] < 2:
        n = 0 if subj.empty else int(subj["Ncycles"].iloc[0])
        return None if n == 0 else flag("Premenstrual pattern (PMDD check)", "keep an eye on",
                                        [f"{n} cycle with enough check-ins before and after the period; at least 2 are needed."],
                                        "guideline", "DSM-5 / C-PASS (Eisenlohr-Moul et al. 2017)")
    s = subj.iloc[0]
    if s["dx"] in ("PMDD", "MRMD"):
        good = cyc[cyc.included & cyc.DSM5_A]
        return flag("Premenstrual pattern (PMDD check)", "worth checking",
                    [f"In {int(s['N_MRMD'])} of {int(s['Ncycles'])} cycles your mood or calm ratings were clearly worse in the "
                     "7 days before your period and back to normal 4-10 days after it (C-PASS rules).",
                     "The app asks 5 of the 24 symptoms used for a PMDD diagnosis, so a full 2-cycle symptom diary "
                     "(DRSP) is needed to confirm it."],
                    "guideline", "DSM-5 criterion D; C-PASS (Eisenlohr-Moul et al. 2017)",
                    next_step="Keep the full DRSP diary for 2 cycles and bring it to your doctor.")
    return None


# ----------------------------------------------------------------------------------------------- cycles (FIGO)
def period_starts(daily: pd.DataFrame) -> list:
    """First bleeding day after >= 7 days without bleeding."""
    if "menstruating" not in daily:
        return []
    b = daily.set_index("date")["menstruating"].fillna(0).astype(int)
    days = b[b == 1].index.sort_values()
    starts, last = [], None
    for t in days:
        if last is None or (t - last).days > 7:
            starts.append(t)
        last = t
    return starts


def period_lengths(daily: pd.DataFrame) -> list:
    b = daily.set_index("date")["menstruating"].fillna(0).astype(int)
    out = []
    for st in period_starts(daily):
        n, t, gap = 0, st, 0
        while gap <= 1:                       # allow one day without logged bleeding inside a period
            if b.get(t, 0) == 1:
                n = (t - st).days + 1; gap = 0
            else:
                gap += 1
            t += pd.Timedelta(days=1)
        out.append(n)
    return out


def cycle_flags(cycle_lengths: list, bleed_lengths: list | None = None, robust: bool = True):
    """FIGO 2018 normal limits applied to complete cycles (start to next start).
    robust (v1.5, our choice, not FIGO): with 4+ cycles, the single cycle farthest from her median is left out of the
    spread, so one unusual month (illness, travel, a missed log) does not trigger the flag on its own; it is still
    mentioned as 'keep an eye on'. Tested in scripts/phase12b_figo_robust.py."""
    out = []
    L = [int(x) for x in cycle_lengths if 10 <= x <= 120]   # very short/long gaps are likely logging problems
    if len(L) >= 3:
        L = L[-12:]
        med, spread = float(np.median(L)), max(L) - min(L)
        raw_spread, odd = spread, None
        if robust and len(L) >= 4:
            odd = max(L, key=lambda x: abs(x - med))
            rest = list(L); rest.remove(odd)
            spread = max(rest) - min(rest)
        reasons = []
        if med < 24 or med > 38:
            reasons.append(f"Your typical cycle is {med:.0f} days; the normal range is 24-38 days.")
        if spread > 9:
            reasons.append(f"Your cycles varied from {min(L)} to {max(L)} days ({raw_spread} days apart"
                           + (f"; {spread} days even without your most unusual cycle" if odd is not None else "")
                           + "); normally the difference is at most 7-9 days.")
        elif raw_spread > 9 and odd is not None:
            out.append(flag("One unusual cycle", "keep an eye on",
                            [f"One cycle lasted {odd} days, while your other cycles were at most {spread} days apart "
                             "(normal). One unusual month is common (illness, stress, travel); mention it if it happens again."],
                            "guideline", "FIGO 2018 (our rule: one outlier cycle ignored)"))
        if reasons:
            out.append(flag("Irregular or unusual cycles", "worth checking", reasons + [
                "Common reasons include stress, weight change, thyroid problems or polycystic ovary syndrome (PCOS); "
                "only a doctor can tell which applies."], "guideline", "FIGO 2018 normal menstrual limits",
                next_step="Show your cycle log to a doctor or gynaecologist."))
        elif spread in (8, 9):
            out.append(flag("Cycle variation at the upper normal limit", "keep an eye on",
                            [f"Your cycles varied by {spread} days (normal up to 7-9)."], "guideline", "FIGO 2018"))
    if bleed_lengths:
        long_ = [x for x in bleed_lengths if x > 8]
        if long_:
            out.append(flag("Long periods", "worth checking",
                            [f"{len(long_)} of your last {len(bleed_lengths)} periods lasted more than 8 days "
                             f"(longest {max(long_)} days); the normal limit is 8 days."],
                            "guideline", "FIGO 2018 normal menstrual limits",
                            next_step="Mention it to your doctor, especially if you also feel very tired."))
    return out


# ----------------------------------------------------------------------------------------------- medication
def med_change_flag(rhr: pd.Series, change_date, min_days: int = 7):
    """Resting HR in the 14 days before a dose change vs days 3-16 after, compared with HER OWN usual
    fortnight-to-fortnight changes before the dose change (personal 95th percentile). rhr: daily series."""
    rhr = rhr.dropna().sort_index()
    if change_date is None or rhr.empty:
        return None
    t = pd.Timestamp(change_date)
    before = rhr[(rhr.index >= t - pd.Timedelta(days=14)) & (rhr.index < t)]
    after = rhr[(rhr.index >= t + pd.Timedelta(days=3)) & (rhr.index <= t + pd.Timedelta(days=16))]
    if len(before) < min_days or len(after) < min_days:
        return None
    diff = after.mean() - before.mean()
    hist = rhr[rhr.index < t - pd.Timedelta(days=14)]
    null = personal_shift_null(hist)
    limit = np.nanpercentile(null, 95) if len(null) >= 10 else 5.0
    reasons = [f"Resting heart rate: {before.mean():.0f} bpm in the 2 weeks before the change, {after.mean():.0f} bpm after "
               f"({diff:+.1f} bpm)."]
    if after.rolling(7).mean().max() > 120:
        return flag("Heart rate after ADHD medication change", "discuss soon",
                    reasons + ["Your resting heart rate stayed above 120 bpm for a week (NICE action threshold)."],
                    "guideline", "NICE NG87 (monitor heart rate after dose changes)",
                    next_step="Contact your prescribing doctor soon.")
    if diff > max(limit, 3.0):
        return flag("Heart rate after ADHD medication change", "worth checking",
                    reasons + [f"That is more than your usual 2-week ups and downs (up to {limit:.1f} bpm in 95% of cases)."],
                    "guideline", "NICE NG87 (monitor heart rate and blood pressure after each dose change)",
                    next_step="Mention it at your next medication review; check your blood pressure too.")
    return None


def personal_shift_null(series: pd.Series) -> np.ndarray:
    """Differences between consecutive 14-day windows (with a 3-day gap) in her own history."""
    s = series.dropna()
    if len(s) < 40:
        return np.array([])
    daily = s.resample("D").mean()
    out = []
    for i in range(0, len(daily) - 33, 3):
        a = daily.iloc[i:i + 14]; b = daily.iloc[i + 17:i + 31]
        if a.notna().sum() >= 7 and b.notna().sum() >= 7:
            out.append(b.mean() - a.mean())
    return np.array(out)


# ----------------------------------------------------------------------------------------------- sleep, BP, mood
def sleep_flag(daily: pd.DataFrame, prob=None, prob_reasons=None):
    last = daily.sort_values("date").tail(28)
    s = last["sleep_min"].dropna() / 60 if "sleep_min" in last else pd.Series(dtype=float)
    reasons, level = [], None
    if len(s) >= 14 and s.mean() < 7:
        reasons.append(f"You slept {s.mean():.1f} h on average over the last {len(s)} nights; adults need 7 h or more.")
        level = "keep an eye on"
        if "energy" in last and last["energy"].notna().sum() >= 7 and (last["energy"] <= 2).mean() > 0.5:
            reasons.append("You rated your energy as low on more than half of the days.")
            level = "worth checking"
    if prob is not None and prob >= 0.35:
        reasons.append(f"Model: about {prob:.0%} of people with heart-rate and activity patterns like yours reported a "
                       "diagnosed sleep disorder (research data, US adults; not a diagnosis).")
        reasons += prob_reasons or []
        level = level or "keep an eye on"
    if not level:
        return None
    used_model = prob is not None and prob >= 0.35
    return flag("Sleep problem (insomnia or sleep apnea check)", level, reasons,
                "guideline + model" if used_model else "guideline",
                "AASM/SRS sleep duration consensus 2015" + ("; calibrated model trained on OpenMHC (AUROC 0.65)" if used_model else ""),
                probability=prob if used_model else None,
                next_step="Ask your doctor about a sleep assessment (e.g. the Insomnia Severity Index or a sleep apnea screen).")


def bp_flag(bp: pd.DataFrame | None, prob=None, prob_reasons=None):
    """bp: columns date, sys, dia (home readings). NICE: discard first day, average the rest (>= 4 days)."""
    if bp is not None and len(bp):
        b = bp.dropna().sort_values("date")
        b = b[b["date"] >= b["date"].max() - pd.Timedelta(days=13)]
        if b["date"].dt.normalize().nunique() >= 5:
            b = b[b["date"].dt.normalize() > b["date"].dt.normalize().min()]
            s, dd = b["sys"].mean(), b["dia"].mean()
            if s >= 150 or dd >= 95:
                return flag("High blood pressure", "discuss soon", [f"Your home average is {s:.0f}/{dd:.0f} mmHg "
                            f"({len(b)} readings); 150/95 or more is stage 2 in NICE guidance."], "guideline", "NICE NG136",
                            next_step="See your doctor soon.")
            if s >= 135 or dd >= 85:
                return flag("High blood pressure", "worth checking", [f"Your home average is {s:.0f}/{dd:.0f} mmHg "
                            f"({len(b)} readings); 135/85 or more counts as high in NICE guidance."], "guideline", "NICE NG136",
                            next_step="Show the readings to your doctor.")
            return None
    if prob is not None and prob >= 0.35:
        return flag("High blood pressure (no home readings yet)", "keep an eye on",
                    [f"Model: about {prob:.0%} of people with patterns like yours reported high blood pressure "
                     "(research data, US adults; not a diagnosis)."] + (prob_reasons or []),
                    "model", "Model trained on OpenMHC (AUROC 0.73 with age and sex)", probability=prob,
                    next_step="Measure your blood pressure at home for 7 days (morning and evening).")
    return None


def mood_prompts(daily: pd.DataFrame):
    """PHQ/GAD items ask about 'more than half the days' in the last 2 weeks -> offer the questionnaire then."""
    last = daily.sort_values("date").tail(14)
    out = []
    for col, name, q in [("mood", "Low mood for 2 weeks", "PHQ-8"), ("calm", "Stress or worry for 2 weeks", "GAD-7")]:
        if col in last and last[col].notna().sum() >= 7 and (last[col] <= 2).mean() > 0.5:
            out.append(flag(name, "keep an eye on", [f"Your {col} rating was low (1-2 of 5) on more than half of the last 14 days."],
                            "questionnaire prompt", f"{q} asks about 'more than half the days' in 2 weeks",
                            next_step=f"Take the short {q} questionnaire below."))
    return out


def questionnaire_flag(kind: str, score: int):
    if kind == "PHQ-8" and score >= 10:
        return flag("Possible depression (PHQ-8)", "discuss soon" if score >= 15 else "worth checking",
                    [f"PHQ-8 score {score} (10 or more = likely current depression; 15+ = moderately severe)."],
                    "questionnaire", "Kroenke et al. 2009 (PHQ-8); PHQ-9 cut-off 10: sensitivity 88%, specificity 88%",
                    next_step="Talk to your doctor or therapist about these results.")
    if kind == "GAD-7" and score >= 10:
        return flag("Possible anxiety disorder (GAD-7)", "discuss soon" if score >= 15 else "worth checking",
                    [f"GAD-7 score {score} (10 or more: sensitivity 89%, specificity 82% for generalised anxiety disorder)."],
                    "questionnaire", "Spitzer et al. 2006 (GAD-7)",
                    next_step="Talk to your doctor or therapist about these results.")
    return None


def device_flags(events: dict):
    out = []
    if events.get("irregular_rhythm", 0) > 0:
        out.append(flag("Irregular heart rhythm alert", "discuss soon",
                        [f"Your Apple Watch sent {events['irregular_rhythm']} irregular-rhythm notification(s) (possible atrial fibrillation)."],
                        "device", "Apple irregular rhythm notification (FDA-cleared)", next_step="Show this to your doctor."))
    if events.get("high_hr", 0) > 0:
        out.append(flag("High heart rate alerts", "worth checking",
                        [f"Your Apple Watch sent {events['high_hr']} high-heart-rate notification(s) while you were inactive."],
                        "device", "Apple high heart rate notification", next_step="Mention it to your doctor."))
    return out


def sort_flags(flags):
    flags = [f for f in flags if f]
    return sorted(flags, key=lambda f: LEVEL_ORDER.get(f["level"], 9))
