"""Brain Weather synthetic data generator, v1.7 (10 Dec 2026). Produces SYNTHETIC people, not real people.

v1.7 = copy of the frozen v1.6 generator (generator_v1_6.py, untouched) plus (docs/OPEN_ITEMS.md A1-A3, settings_v1_7.yaml):
  - cramps ('pain', 0/1/2) and the new breast_tenderness item: cycle timing by window and day-to-day persistence from
    fem-state (scripts/step3e), persistence and same-day link calibrated (scripts/step3f)
  - medication x cycle switched on: part of the medication relief is lost in a cyclical responder's window (de Jong 2023)
  - support actions: the app suggests a random action on some days; she follows it with her own probability; each action has
    a general and a person-specific momentary effect, of which a part is left at the evening check-in (step 6 evidence)
  - every new random draw comes from a separate generator (seed + 2), so with the new effects switched off
    (--set medication.cycle_loss_in_window=0 support.suggest_rate=0) all v1.6 columns except 'pain' come out identical
    (tests/run_all.py check 8)
Usage: python -m bw.synth.generator_v1_7 [--randomise] [--out data/synthetic/v1_7_fixed] [--set key=value ...]

Previous header (v1.6):

Brain Weather synthetic data generator, v1.6 (9 Dec 2026). Produces SYNTHETIC people, not real people.

v1.6 = copy of the frozen v1.5 generator (generator.py, untouched) plus the decisions in docs/STEP3A_SETTINGS.md:
  - 1,000 men next to the 2,000 women (no cycle, no PMDD; sex-specific baselines)
  - check-in items restless_impulsive and sensory_overload (1-5, 5 = very much)
  - watch signals sleep_latency_min, wakeups, resp_rate, walking_hr, stand_time, noise_dba; app signal reminder_response_min
  - ADHD sleep spread (Denyer 2025), ADHD sleep onset 0.5 h (range 0-1 h)
  - check-in formats full / coarse / single (70 / 20 / 10)
  - domain randomisation (--randomise): each person draws the settings listed in settings_v1_6.yaml 'randomise' across their ranges;
    the draws are saved in persons.csv as dr__<section>__<name> columns (fixed mode saves the fixed values the same way)
Usage: python -m bw.synth.generator_v1_6 [--randomise] [--n-women 2000] [--n-men 1000] [--days 180] [--seed 20261209]
                                         [--out data/synthetic/v1_6_fixed] [--set new_links.noise_to_overload=0 ...]

Original v1 header:

Implements the spec "Synthetic data specification (draft for team decision)", sections 3-5 and 8:
  persons.csv  one row per woman, 30 columns (9 visible, 21 hidden)
  daily.csv    one row per woman per day, 31 columns (what the app / model / agent sees)
  truth.csv    one row per woman per day, 16 columns (answers, for scoring only)
Every number is read from settings.yaml, where each has a source (Ours / Lit / Assume).

Usage: python -m bw.synth.generator [--n 2000] [--days 180] [--seed 20261203] [--out data_synth/v1]
                                     [--set medication.cycle_loss_in_window=0.3 ...]
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
ITEMS = ["mood", "calm", "energy", "focus", "task_start"]
WINDOWS = ["week_before", "period_1_3", "days_4_8", "rest"]


def load_settings(path=HERE / "settings_v1_7.yaml", overrides=()):
    S = yaml.safe_load(open(path))
    for o in overrides:                                   # e.g. medication.cycle_loss_in_window=0.3
        key, val = o.split("=", 1)
        a, b = key.split(".")
        S[a][b]["value" if "value" in S[a][b] else "rate"] = yaml.safe_load(val)
    return S


def v(S, a, b):
    return S[a][b]["value"]


def fixed_value(S, key):
    a, b = key.split(".")
    e = S[a][b]
    return e["value"] if "value" in e else e["rate"]


def draw_params(S, n, rng_dr, randomise):
    """Per-person values of the 'randomise' keys: uniform in their range if randomise, else the fixed value.
    Drawn from a separate generator so the main random stream is the same in both modes."""
    out = {}
    for key in S["randomise"]["keys"]["value"]:
        a, b = key.split(".")
        lo, hi = S[a][b]["range"]
        u = rng_dr.uniform(lo, hi, n)
        out["dr__" + key.replace(".", "__")] = u if randomise else np.full(n, float(fixed_value(S, key)))
    return pd.DataFrame(out)


def g(p, key):
    """per-person value of a randomised setting (column dr__section__name in the persons table)"""
    return float(p["dr__" + key.replace(".", "__")])


# --------------------------------------------------------------------------------------------------- persons
def make_persons(S, n_women, n_men, rng, rng_dr, randomise=False, rng_new=None):
    n = n_women + n_men
    P = pd.DataFrame({"person_id": [f"W{i + 1:04d}" for i in range(n_women)] + [f"M{i + 1:04d}" for i in range(n_men)]})
    P["sex"] = ["female"] * n_women + ["male"] * n_men
    male = (P.sex == "male").values
    DR = draw_params(S, n, rng_dr, randomise)
    P["age"] = rng.integers(18, 46, n)
    share = np.where(male, v(S, "men", "adhd_share"), v(S, "population", "adhd_share"))
    P["adhd"] = (rng.random(n) < share).astype(int)
    med = np.full(n, "none", dtype=object)
    on = (P.adhd == 1) & (rng.random(n) < DR["dr__population__medicated_share_adhd"].values)
    stim = rng.random(n) < v(S, "population", "stimulant_share_of_medicated")
    med[on & stim] = "stimulant"; med[on & ~stim] = "non-stimulant"
    P["medication"] = med
    c = v(S, "population", "contraception")
    P["contraception"] = np.where(male, "n/a", rng.choice(list(c), n, p=list(c.values())))
    P["cycle_status"] = np.where(male, "none", np.where(P.contraception.isin(["none", "copper_iud"]), "natural", "hormonal"))
    q = S["questionnaires"]
    for col, key, hi in [("asrs18_total", "asrs18", 72), ("wurs_total", "wurs", 100)]:
        mu = np.where(P.adhd == 1, q[key]["value"]["adhd"][0], q[key]["value"]["no_adhd"][0])
        sd = np.where(P.adhd == 1, q[key]["value"]["adhd"][1], q[key]["value"]["no_adhd"][1])
        P[col] = np.clip(np.round(rng.normal(mu, sd)), 0, hi).astype(int)
    P["watch_has_temp"] = (rng.random(n) < DR["dr__population__watch_has_temp_share"].values).astype(int)
    # ---- hidden
    P["presentation"] = np.where(P.adhd == 1, np.where(rng.random(n) < v(S, "population", "inattentive_share_adhd"),
                                                       "inattentive", "combined"), "none")
    cy = S["cycle"]
    P["cycle_len_mean"] = np.where(male, np.nan, np.clip(rng.normal(*cy["cycle_len_mean"]["value"], n), *cy["cycle_len_mean"]["clip"]).round(1))
    P["cycle_len_sd"] = np.where(male, np.nan, rng.uniform(*cy["cycle_len_sd"]["value"], n).round(2))
    P["period_len"] = np.where(male, np.nan, np.clip(np.round(rng.normal(*cy["period_len"]["value"], n)), *cy["period_len"]["clip"]))
    P["luteal_len"] = np.where(male, np.nan, np.clip(np.round(rng.normal(*cy["luteal_days"]["value"], n)), *cy["luteal_days"]["clip"]))
    natural = (P.cycle_status == "natural").values
    p_resp = np.where(P.adhd == 1, DR["dr__population__responder_share_adhd"].values, DR["dr__population__responder_share_no_adhd"].values)
    P["cyclical_responder"] = (natural & (rng.random(n) < p_resp)).astype(int)
    w = v(S, "population", "responder_window_probs")
    P["responder_window"] = np.where(P.cyclical_responder == 1, rng.choice(list(w), n, p=list(w.values())), "none")
    P["responder_effect_sd"] = np.where(P.cyclical_responder == 1, rng.uniform(*v(S, "population", "responder_effect_sd"), n), 0).round(2)
    for col, key in [("pmdd", "pmdd_share"), ("depression", "depression_share"), ("anxiety", "anxiety_share")]:
        sh = v(S, "population", key)
        shm = v(S, "men", key) if key != "pmdd_share" else {"adhd": 0.0, "no_adhd": 0.0}
        p = np.where(male, np.where(P.adhd == 1, shm["adhd"], shm["no_adhd"]), np.where(P.adhd == 1, sh["adhd"], sh["no_adhd"]))
        P[col] = (rng.random(n) < p).astype(int)
    P.loc[~natural, "pmdd"] = 0
    b = S["baselines"]
    z1, z2 = rng.normal(size=n), rng.normal(size=n)
    r = b["rhr_hrv_person_corr"]["value"]
    Mn = S["men"]
    P["rhr_base"] = (b["rhr"]["value"][0] + b["rhr"]["value"][1] * z1 + male * Mn["rhr_bpm"]["value"]).round(1)
    P["hrv_base"] = (b["hrv_sdnn_median"]["value"] * np.exp(b["hrv_log_sd"]["value"] * (r * z1 + math.sqrt(1 - r * r) * z2))
                     * (1 + male * Mn["hrv_sdnn_rel"]["value"])).round(1)
    P["sleep_base_min"] = (rng.normal(*b["sleep_min"]["value"], n) + male * Mn["sleep_min"]["value"]).round(0)
    P["onset_base_h"] = (rng.normal(*b["onset_h"]["value"], n) + np.where(P.adhd == 1, DR["dr__adhd_effects__onset_shift_h"].values, 0)).round(2)
    P["steps_base"] = (b["steps_median"]["value"] * np.exp(rng.normal(0, b["steps_log_sd"]["value"], n))).round(0)
    P["state_carryover"] = np.clip(rng.normal(v(S, "links", "state_ar_phi"), 0.10, n), 0, 0.7).round(2)
    P["scale_style"] = np.where(rng.random(n) < v(S, "checkin_layer", "narrow_scale_share"), "narrow", "full")
    P["checkin_rate"] = rng.beta(*v(S, "checkin_layer", "checkin_rate"), n).round(3)
    P["engagement_decay"] = np.clip(rng.normal(DR["dr__checkin_layer__decline_per_week"].values, v(S, "checkin_layer", "decline_sd_between"), n), 0, None).round(4)
    P["wear_rate"] = rng.beta(*v(S, "watch_layer", "wear_rate"), n).round(3)
    adh = np.clip(rng.normal(*v(S, "medication", "adherence"), n), 0.4, 1.0).round(3)
    P["med_adherence"] = np.where(P.medication != "none", adh, np.nan)
    # ---- v1.6 visible
    fm = v(S, "checkin_formats", "shares")
    P["checkin_format"] = rng.choice(list(fm), n, p=list(fm.values()))
    # ---- v1.6 hidden: person parts of the new items and signals
    NI = S["new_items"]
    ra = NI["restless_adhd_sd"]["value"]
    kc = NI["restless_rating_calib"]["value"]                         # step 3d: so the 1-5 answers show the published gaps
    shift_r = np.where(P.presentation == "combined", ra["combined"] * kc["combined"],
                       np.where(P.presentation == "inattentive", ra["inattentive"] * kc["inattentive"], 0.0)) \
        * DR["dr__new_items__restless_adhd_scale"].values \
        + np.where(male & (P.adhd == 0), Mn["restless_sd_no_adhd"]["value"] * kc["men_no_adhd"], 0.0)
    P["restless_person"] = (shift_r + rng.normal(0, math.sqrt(NI["restless_icc"]["value"]), n)).round(3)
    P["overload_person"] = (np.where(P.adhd == 1, NI["overload_adhd_sd"]["value"] * NI["overload_rating_calib"]["value"], 0.0)
                            + rng.normal(0, 1, n) * np.sqrt(1 - DR["dr__new_items__overload_day_share"].values)).round(3)
    NS = S["new_signals"]
    sx = np.where(male, "male", "female")
    for col, key in [("resp_base", "resp_rate"), ("walking_hr_base", "walking_hr"), ("stand_base", "stand_time")]:
        m_ = np.array([NS[key]["value"][s_][0] for s_ in sx]); sd_ = np.array([NS[key]["value"][s_][1] for s_ in sx])
        P[col] = np.clip(rng.normal(m_, sd_), 0, None).round(2)
    P["noise_base_dba"] = rng.normal(*NS["noise_dba"]["value"], n).round(1)
    AP = S["app"]
    P["reminder_median_min"] = (DR["dr__app__reminder_median_min"].values * np.where(P.adhd == 1, AP["reminder_adhd_mult"]["value"], 1.0)).round(1)
    # ---- v1.7 hidden: support layer person parts (separate random stream)
    SU = S["support"]
    m_, s_ = SU["compliance"]["value"]; k_ = m_ * (1 - m_) / s_ ** 2 - 1          # beta with this mean and SD
    P["support_compliance"] = rng_new.beta(m_ * k_, (1 - m_) * k_, n).round(3)
    P["support_general"] = rng_new.normal(*SU["general_benefit"]["value"], n).round(3)
    cv = SU["specific_cv"]["value"]
    for a, mu_a in SU["specific_effect"]["value"].items():
        P["eff__" + a] = (mu_a * (1 + cv * rng_new.normal(0, 1, n))).round(3)
    return pd.concat([P, DR], axis=1)


# --------------------------------------------------------------------------------------------------- one woman
def ar1(rng, T, phi, sd):
    x = np.zeros(T); x[0] = rng.normal(0, sd / math.sqrt(1 - phi * phi + 1e-9))
    for t in range(1, T):
        x[t] = phi * x[t - 1] + rng.normal(0, sd)
    return x


def episodes(rng, T, rate, dur):
    flag = np.zeros(T, bool); starts = []
    t = 0
    while t < T:
        if rng.random() < rate:
            d = int(rng.integers(dur[0], dur[1] + 1)); starts.append((t, d)); flag[t:t + d] = True; t += d
        else:
            t += 1
    return flag, starts


def cycle_calendar(p, rng, T, S):
    """cycle_day, days_to_next, phase, window, bleeding (truth calendar) for one woman."""
    cday = np.full(T, np.nan); to_next = np.full(T, np.nan)
    phase = np.full(T, None, dtype=object); window = np.full(T, None, dtype=object); bleed = np.full(T, "none", dtype=object)
    if p.sex == "male":                                    # v1.6: no cycle
        return cday, to_next, phase, window, np.full(T, None, dtype=object)
    if p.contraception == "pill":                          # withdrawal bleed every 28 days, no phases
        off = int(rng.integers(0, 28))
        for t in range(T):
            if (t + off) % 28 < 4:
                bleed[t] = "flow"
        return cday, to_next, phase, window, bleed
    if p.contraception == "hormonal_iud":
        bleed[rng.random(T) < 0.05] = "spotting"
        return cday, to_next, phase, window, bleed
    plen = int(p.period_len) + (1 if p.contraception == "copper_iud" else 0)
    L = int(p.luteal_len)
    first = -int(rng.integers(0, int(p.cycle_len_mean)))
    starts = [first]
    while starts[-1] < T + 45:
        starts.append(starts[-1] + int(np.clip(round(rng.normal(p.cycle_len_mean, p.cycle_len_sd)), 21, 45)))
    starts = np.array(starts)
    for t in range(T):
        s = starts[starts <= t].max(); n_ = starts[starts > t].min()
        cday[t] = t - s + 1; to_next[t] = n_ - t
        if cday[t] <= plen:
            phase[t] = "menstrual"; bleed[t] = "flow"
        elif L <= to_next[t] <= L + 2:
            phase[t] = "ovulatory"
        elif to_next[t] < L:
            phase[t] = "luteal"
        else:
            phase[t] = "follicular"
        if cday[t] <= 3:
            window[t] = "period_1_3"
        elif cday[t] <= 8:
            window[t] = "days_4_8"
        elif to_next[t] <= 7:
            window[t] = "week_before"
        else:
            window[t] = "rest"
    bleed[(bleed == "none") & (rng.random(T) < 0.02)] = "spotting"
    return cday, to_next, phase, window, bleed


LUTEAL_CURVE = None   # set from settings: fem-state RHR deviation by days before the period (1 = day before)


def luteal_shape(to_next, L=14):
    """Mean 1 over her L luteal days, shaped like the fem-state RHR curve by days before the period; 0 elsewhere."""
    c = np.clip(np.asarray(LUTEAL_CURVE, float), 0, None)
    c = np.concatenate([c, np.full(max(0, L - len(c)), c[-1])])[:L]
    c = c / c.mean()
    g = np.zeros_like(to_next, dtype=float)
    m = (to_next >= 1) & (to_next <= L)
    g[m] = c[(to_next[m] - 1).astype(int)]
    return g


WIN17 = {"period_1_3": "period_days_1_3", "days_4_8": "days_4_8", "week_before": "week_before", "rest": "other", None: "other"}
SYM17 = None   # set in generate(): shares by window and calibrated persistence (step3e / step3f files)


def cycle_symptoms(rng_new, T, window, sym):
    """v1.7: cramps and breast tenderness, 0 none / 1 mild / 2 strong. Each has a hidden day-to-day level (AR(1), variance 1)
    with persistence phi; their daily innovations are correlated (rho). Cut-points per cycle window give the fem-state shares."""
    from statistics import NormalDist
    Q = NormalDist().inv_cdf
    C = sym["calib"]; out = {}
    e1 = rng_new.normal(0, 1, T); e2 = C["rho"] * e1 + math.sqrt(1 - C["rho"] ** 2) * rng_new.normal(0, 1, T)
    for name, e, phi in [("cramps", e1, C["phi_cramps"]), ("sorebreasts", e2, C["phi_sorebreasts"])]:
        x = np.zeros(T); x[0] = e[0]
        for t in range(1, T):
            x[t] = phi * x[t - 1] + math.sqrt(1 - phi * phi) * e[t]
        sh = sym[name + "_by_window"]
        lo = np.array([Q(min(max(sh[WIN17.get(w, "other")]["none"], 1e-4), 1 - 1e-4)) for w in window])
        hi = np.array([Q(min(max(sh[WIN17.get(w, "other")]["none"] + sh[WIN17.get(w, "other")]["mild"], 1e-4), 1 - 1e-4)) for w in window])
        out[name] = np.where(x < lo, 0, np.where(x < hi, 1, 2)).astype(float)
    return out["cramps"], out["sorebreasts"]


def support_layer(p, S, T, rng_new):
    """v1.7: what the app suggested, whether she did it, and the effects (state, focus answers, steps, bedtime)."""
    SU = S["support"]; acts = list(SU["actions"]["value"])
    sugg = rng_new.random(T) < SU["suggest_rate"]["value"]
    which = rng_new.integers(0, len(acts), T)
    done = sugg & (rng_new.random(T) < p.support_compliance)
    k = g(p, "support.evening_carryover")
    eff_state = np.zeros(T); focus_off = np.zeros(T); steps_add = np.zeros(T); light = np.zeros(T)
    for t in np.where(done)[0]:
        a = acts[which[t]]
        if a == "morning_light":
            light[t] = 1
            continue
        eff_state[t] = -k * (p.support_general + (0.0 if a == "focus_sprint" else p["eff__" + a]))
        if a == "focus_sprint":
            focus_off[t] = k * p["eff__focus_sprint"]
        if a == "movement":
            steps_add[t] = SU["movement_steps"]["value"]
    uses14 = np.convolve(light, np.ones(14))[:T]                      # light uses in the last 14 days incl. today
    onset_shift = SU["light_onset_shift_h"]["value"] * np.minimum(1.0, uses14 / 10)
    suggested = np.where(sugg, np.array(acts, dtype=object)[which], None)
    return suggested, np.where(sugg, done.astype(float), np.nan), eff_state, focus_off, steps_add, onset_shift


def simulate(p, S, T, rng, start_date, rng_new=None):
    dates = pd.date_range(start_date, periods=T, freq="D")
    wk = np.asarray(dates.dayofweek >= 5, dtype=float)
    cday, to_next, phase, window, bleed_true = cycle_calendar(p, rng, T, S)
    natural = p.cycle_status == "natural"
    male = p.sex == "male"
    lut = luteal_shape(np.nan_to_num(to_next, nan=99), int(p.luteal_len)) if natural else np.zeros(T)
    cy, E, A, M, L = S["cycle"], S["events"], S["adhd_effects"], S["medication"], S["links"]

    # ---- events
    ill, ill_st = episodes(rng, T, E["illness"]["rate"], E["illness"]["duration"])
    stress, _ = episodes(rng, T, E["stress_period"]["rate"], E["stress_period"]["duration"])
    travel, trips = episodes(rng, T, E["travel"]["rate"], E["travel"]["duration"])
    alcohol = rng.random(T) < g(p, "events.alcohol")
    workout = rng.random(T) < g(p, "events.intense_workout")
    dose_change = np.zeros(T, bool)
    if p.medication != "none" and rng.random() < g(p, "medication.dose_changes_per_180d") * T / 180:
        dose_change[int(rng.integers(0, T))] = True
    # illness profiles relative to symptom onset day s (Hunter et al. 2023; shape Assume)
    ill_rhr = np.zeros(T); ill_sleep = np.zeros(T); ill_eff = np.zeros(T); ill_steps = np.zeros(T); ill_state = np.zeros(T); ill_flag = np.zeros(T, bool)
    rhr_prof = dict(zip(range(-2, 10), [0.3, 0.6, 0.9, 1.0, 0.9, 0.8, 0.6, 0.4, 0.3, 0.2, 0.1, 0.05]))
    slp_prof = dict(zip(range(-1, 6), [0.4, 1.0, 1.0, 0.6, 0.3, 0.15, 0.05]))
    stp_prof = dict(zip(range(-1, 4), [0.4, 1.0, 0.7, 0.4, 0.15]))
    for s, _d in ill_st:
        s = s + 2
        for o, f in rhr_prof.items():
            if 0 <= s + o < T: ill_rhr[s + o] += f * E["illness"]["rhr_peak"]
        for o, f in slp_prof.items():
            if 0 <= s + o < T:
                ill_sleep[s + o] += f * E["illness"]["sleep_peak"]; ill_eff[s + o] += f * E["illness"]["eff_peak"]
        for o, f in stp_prof.items():
            if 0 <= s + o < T: ill_steps[s + o] += f * E["illness"]["steps_day0"]
        for o in range(0, 5):
            if 0 <= s + o < T: ill_state[s + o] += E["illness"]["state"] * (1 - o / 5)
        ill_flag[max(0, s - 2):min(T, s + 7)] = True
    trip_onset = np.zeros(T)
    for s, d in trips:
        trip_onset[s:s + d] = rng.normal(0, E["travel"]["onset_jump_sd"])

    # ---- medication
    taken = np.full(T, "not on medication", dtype=object); dose = np.zeros(T)
    if p.medication != "none":
        r_ = rng.random(T)
        taken = np.where(r_ < p.med_adherence * 0.95, "full", np.where(r_ < p.med_adherence, "reduced", "skipped")).astype(object)
        dose = np.where(taken == "full", 1.0, np.where(taken == "reduced", 0.5, 0.0))
    if p.cyclical_responder and p.responder_window == "ovulatory":
        in_resp_window = (phase == "ovulatory")
    elif p.cyclical_responder:
        in_resp_window = (window == p.responder_window)
    else:
        in_resp_window = np.zeros(T, bool)
    loss = g(p, "medication.cycle_loss_in_window")                    # v1.7: randomised key (v1.6: always 0)
    relief = dose * g(p, "medication.state_relief_on_dose") * np.where(in_resp_window, 1 - loss, 1.0)

    # ---- hidden state
    mu = (A["state_mean_shift"]["value"] if p.adhd else 0) + (g(p, "adhd_effects.comorbid_depression_state") if p.depression else 0) \
        + (g(p, "adhd_effects.comorbid_anxiety_state") if p.anxiety else 0)
    sd = A["state_noise_mult"]["value"] if (p.depression or p.anxiety) else 1.0   # Lit: instability tracks depression/anxiety
    c = np.where(in_resp_window, p.responder_effect_sd, 0.0)
    if p.pmdd:
        c = c + np.where(window == "week_before", g(p, "adhd_effects.pmdd_week_before_state"), 0.0)
    WR = S["weekly_rhythm"]["value"]; dow = dates.dayofweek.values
    def weekly(f, scale):
        """personal weekday routine: share f of within-person variance, calibrated to the real 7-day r"""
        prof = rng.normal(0, 1, 7); prof = prof - prof.mean()
        return np.sqrt(f / (1 - f)) * scale * prof[dow]
    drive = weekly(WR["state"], sd) + mu + c + ill_state + stress * E["stress_period"]["state"] + workout * E["intense_workout"]["state"] \
        + wk * S["weekend"]["state"]["value"] + relief + np.roll(dose_change, 0) * 0.3
    sup_sugg, sup_done, sup_state, sup_focus, sup_steps, sup_onset = support_layer(p, S, T, rng_new)   # v1.7
    drive = drive + sup_state
    state = np.zeros(T); prev = rng.normal(mu, sd)
    for t in range(T):
        prev = p.state_carryover * prev + (1 - p.state_carryover) * 0 + drive[t] + rng.normal(0, sd)
        state[t] = prev
    # truth hard day: her worst 20% of the previous 28 days AND above their median (same rule as real data)
    hard = np.full(T, np.nan)
    for t in range(10, T):
        past = state[max(0, t - 28):t]
        hard[t] = float(state[t] >= np.quantile(past, 0.8) and state[t] > np.median(past))
    zs = (state - state.mean()) / (state.std() + 1e-9)

    # ---- body (true values)
    W = S["within_person"]
    alc_next = np.roll(alcohol, 1); alc_next[0] = False
    wo_next = np.roll(workout, 1); wo_next[0] = False
    stim = p.medication == "stimulant"
    rhr_ar = ar1(rng, T, *W["rhr"]["value"])
    rhr_ar = rhr_ar + weekly(WR["rhr"], rhr_ar.std())
    rhr_lut = rng.normal(cy["rhr_luteal_bpm"]["value"], cy["rhr_luteal_between_sd"]["value"])
    hrv_lut = rng.normal(cy["hrv_luteal_rel"]["value"], cy["hrv_luteal_between_sd"]["value"])
    rhr_true = p.rhr_base + rhr_ar + rhr_lut * lut + ill_rhr \
        + alc_next * E["alcohol"]["rhr"] + (dose * g(p, "medication.rhr_bpm_on_dose") if stim else 0) + L["rhr_per_sd"]["value"] * zs
    hrv_noise = ar1(rng, T, *W["hrv_log"]["value"]); hrv_noise = hrv_noise + weekly(WR["hrv"], hrv_noise.std())
    hrv_log = np.log(p.hrv_base) + hrv_noise + np.log1p(np.clip(hrv_lut * lut, -0.5, 0.5)) \
        + L["rhr_hrv_within_log_per_bpm"]["value"] * rhr_ar \
        + stress * np.log1p(E["stress_period"]["hrv_rel"]) + alc_next * np.log1p(E["alcohol"]["hrv_rel"]) \
        + wo_next * np.log1p(E["intense_workout"]["hrv_rel_next"]) - 0.02 * ill_rhr
    hrv_true = np.exp(hrv_log)
    SA = S["sleep_adhd"]; mult = SA["spread_mult"]["value"] if p.adhd else {"sleep_min": 1.0, "onset_h": 1.0, "sleep_eff": 1.0}
    def ar1m(key):                                     # v1.6: ADHD night-to-night spread (Denyer 2025)
        phi, sd_ = W[key]["value"]
        return ar1(rng, T, phi, sd_ * mult[key])
    sl_noise = ar1m("sleep_min"); sl_noise = sl_noise + weekly(WR["sleep_min"], sl_noise.std())
    sleep_true = np.clip(p.sleep_base_min + sl_noise + wk * S["weekend"]["sleep_min"]["value"]
                         + ill_sleep + stress * E["stress_period"]["sleep"] + L["sleep_min_per_sd"]["value"] * zs, 120, 900)
    on_noise = ar1m("onset_h"); on_noise = on_noise + weekly(WR["onset_h"], on_noise.std())
    onset = p.onset_base_h + on_noise + wk * S["weekend"]["onset_h"]["value"] + trip_onset \
        + stress * E["stress_period"]["onset"]          # v1.4: no dose effect on bedtime (no adult value found)
    onset = onset + sup_onset                            # v1.7: morning light
    eff_noise = ar1m("sleep_eff"); eff_noise = eff_noise + weekly(WR["sleep_eff"], eff_noise.std())
    eff = np.clip(S["baselines"]["sleep_eff"]["value"][0] + rng.normal(0, S["baselines"]["sleep_eff"]["value"][1])
                  + (A["sleep_eff_shift"]["value"] if p.adhd else 0) + eff_noise + ill_eff
                  + alc_next * E["alcohol"]["eff"], 50, 100)
    st_noise = ar1(rng, T, *W["steps_log"]["value"]); st_noise = st_noise + weekly(WR["steps"], st_noise.std())
    steps = np.exp(np.log(p.steps_base) + st_noise + travel * np.log1p(E["travel"]["steps_rel"])
                   + L["steps_log_per_sd"]["value"] * zs) + ill_steps + workout * E["intense_workout"]["steps"] + sup_steps   # v1.7
    steps = np.clip(steps, 0, None)
    AC = S["activity"]
    active = np.clip(steps / 1000 * AC["active_per_1000_steps"]["value"] + workout * E["intense_workout"]["active"]
                     + rng.normal(0, AC["active_noise_min"]["value"], T), 0, None)
    sedentary = np.clip(1440 - sleep_true - active - rng.normal(AC["sedentary_offset_min"]["value"], 60, T), 0, None)
    tp_noise = ar1(rng, T, *W["temp"]["value"]); tp_noise = tp_noise + weekly(WR["temp"], tp_noise.std())
    temp = tp_noise + g(p, "cycle.temp_luteal_c") * (lut > 0) * (1 if natural else 0) + 0.2 * (ill_rhr > 0.5)

    # ---- v1.6 new body signals (true values)
    NS = S["new_signals"]; sx = "male" if male else "female"
    rz = rhr_ar / (rhr_ar.std() + 1e-9)                # her day-to-day RHR deviation, standardised
    def own(key, base, r_rhr):
        _, _, wsd, phi = NS[key]["value"][sx]
        z = ar1(rng, T, phi, math.sqrt(1 - phi * phi)); z = z / (z.std() + 1e-9)
        return base + wsd * (r_rhr * rz + math.sqrt(1 - r_rhr * r_rhr) * z)
    ill_resp = np.zeros(T)
    for s, _d in ill_st:
        s = s + 2
        ill_resp[max(0, s - 1):min(T, s + 6)] = NS["resp_illness_sd"]["value"] * NS["resp_rate"]["value"][sx][2]
    resp = own("resp_rate", p.resp_base, NS["resp_rhr_within_r"]["value"]) + ill_resp
    walk = own("walking_hr", p.walking_hr_base, NS["walking_rhr_within_r"]["value"])
    stand = np.clip(own("stand_time", p.stand_base, 0.0), 0, None)
    icc = g(p, "new_signals.noise_icc")
    noise_within_sd = NS["noise_dba"]["value"][1] * math.sqrt((1 - icc) / icc)
    z_noise = rng.normal(0, 1, T)                      # day-to-day persistence not found: independent days (Assume)
    noise = p.noise_base_dba + noise_within_sd * z_noise
    lat_m, lat_sd = SA["latency_min"]["value"]
    lat_m = lat_m + (g(p, "sleep_adhd.latency_adhd_sd") * lat_sd if p.adhd else 0)
    latency = rng.gamma((lat_m / lat_sd) ** 2, lat_sd ** 2 / lat_m, T)
    wk_m, wk_sd = SA["wakeups"]["value"]
    wk_m = wk_m + (g(p, "sleep_adhd.wakeups_adhd_sd") * wk_sd if p.adhd else 0)
    nb_p = wk_m / wk_sd ** 2; nb_n = wk_m * nb_p / (1 - nb_p)
    wakeups = rng.negative_binomial(nb_n, nb_p, T)

    # ---- watch layer
    WL = S["watch_layer"]
    p_wear = np.clip(p.wear_rate - WL["wear_drop_hard_day"]["value"] * np.nan_to_num(hard) - travel * E["travel"]["wear_drop"], 0, 1)
    worn = rng.random(T) < p_wear
    night = worn & (rng.random(T) < g(p, "watch_layer.night_wear"))
    n_hrv = rng.poisson(WL["hrv_readings_mean"]["value"], T)
    hrv_obs = np.array([np.mean(h * (1 + rng.normal(0, WL["hrv_reading_noise_rel"]["value"], k))) if k > 0 else np.nan
                        for h, k in zip(hrv_true, n_hrv)])
    day = dict(
        rhr=np.where(worn, rhr_true + rng.normal(0, 1.0, T), np.nan).round(1),
        hrv_sdnn=np.where(worn, hrv_obs, np.nan).round(1),
        sleep_min=np.where(night, sleep_true + WL["sleep_bias_min"]["value"] + rng.normal(0, WL["sleep_err_sd_min"]["value"], T), np.nan).round(0),
        sleep_onset_h=np.where(night, onset, np.nan).round(2),
        sleep_eff=np.where(night, np.clip(eff + WL["sleep_eff_bias"]["value"] + rng.normal(0, 1.5, T), 50, 100), np.nan).round(1),
        steps=np.where(worn, steps, np.nan).round(0),
        active_min=np.where(worn, active, np.nan).round(0),
        sedentary_min=np.where(worn, sedentary, np.nan).round(0),
        wrist_temp_delta=np.where(night & bool(p.watch_has_temp), temp, np.nan).round(2),
        wear_hours=np.where(worn, np.clip(rng.normal(20, 2, T), 8, 24), np.clip(rng.uniform(0, 6, T), 0, None)).round(1),
        sleep_latency_min=np.where(night, latency, np.nan).round(0),          # v1.6
        wakeups=np.where(night, wakeups, np.nan),
        resp_rate=np.where(night, resp, np.nan).round(1),
        walking_hr=np.where(worn, walk, np.nan).round(0),
        stand_time=np.where(worn, stand, np.nan).round(2),
        noise_dba=np.where(worn, noise, np.nan).round(1),
    )

    # ---- check-in layer
    C = S["checkin_layer"]
    week = np.arange(T) / 7
    p_ci = np.clip(p.checkin_rate - p.engagement_decay * week, C["floor"]["value"], 1) \
        - C["skip_after_hard"]["value"] * np.nan_to_num(np.roll(hard, 1))
    checked = np.zeros(T, bool); prev_c = True
    for t in range(T):                                       # missed check-ins come in runs (streaks)
        pt = min(1.0, p_ci[t] + C["streak_keep"]["value"]) if prev_c else p_ci[t] * C["restart_factor"]["value"]
        checked[t] = rng.random() < pt; prev_c = checked[t]
    copy_p = rng.beta(*C["copy_yesterday"]["value"])
    full_cuts = np.array([-1.5, -0.5, 0.5, 1.5]); narrow_cuts = np.array([-2.2, -0.8, 0.8, 2.2])
    cuts = (narrow_cuts if p.scale_style == "narrow" else full_cuts) + rng.normal(0, 0.3)
    items = {k: np.full(T, np.nan) for k in ITEMS + ["overwhelm", "restless_impulsive", "sensory_overload"]}
    NI, NL = S["new_items"], S["new_links"]
    item_sd = math.sqrt(0.8 ** 2 + C["item_noise_sd"]["value"] ** 2)
    inatt = S["men"]["inattention_items_sd_adhd"]["value"] * item_sd if (male and p.adhd) else 0.0
    r_link = g(p, "new_items.restless_state_link"); r_res = math.sqrt(max(1 - NI["restless_icc"]["value"] - r_link ** 2, 0.01))
    o_link = g(p, "new_items.overload_state_link"); o_noise = g(p, "new_links.noise_to_overload")
    o_res = math.sqrt(max(g(p, "new_items.overload_day_share") - o_link ** 2 - o_noise ** 2, 0.01))
    last = None
    for t in range(T):
        if not checked[t]:
            continue
        if last is not None and rng.random() < copy_p:
            for k in items:
                items[k][t] = items[k][last]
        else:
            for k in ITEMS:
                off = (-inatt + sup_focus[t]) if k in ("focus", "task_start") else 0.0   # v1.7: focus sprint
                items[k][t] = 1 + int(np.sum(-0.8 * zs[t] + off + rng.normal(0, C["item_noise_sd"]["value"]) > cuts))
            items["overwhelm"][t] = 1 + int(np.sum(-0.8 * (zs[t] + 0.5 * stress[t]) + rng.normal(0, C["item_noise_sd"]["value"]) > cuts))
            # v1.6 items, 5 = very much: person part + link to the hidden state (+ noise for overload) + rest
            items["restless_impulsive"][t] = 1 + int(np.sum(p.restless_person + r_link * zs[t] + rng.normal(0, r_res) > cuts))
            items["sensory_overload"][t] = 1 + int(np.sum(p.overload_person + o_link * zs[t] + o_noise * z_noise[t] + rng.normal(0, o_res) > cuts))
        last = t
    pain = np.zeros(T)
    per13 = (window == "period_1_3")
    rp = rng.random(T)
    PN = S["pain"]["value"]
    d48 = (cday >= 4) & (cday <= 8)
    def pick(key):
        s_, m_ = PN[key]["strong"], PN[key]["mild"]
        return np.where(rp < s_, 2, np.where(rp < s_ + m_, 1, 0))
    pain = np.where(per13, pick("period_days_1_3"), np.where(d48, pick("days_4_8"), pick("other"))).astype(float)
    # v1.7: cramps with persistence and cycle timing replace the v1.6 independent days (the draw above is kept so the main
    # random stream is unchanged); breast tenderness is new
    pain, breast = cycle_symptoms(rng_new, T, window if natural else np.full(T, None, dtype=object), SYM17)
    if male:
        pain[:] = np.nan                               # v1.6: period cramps item not asked
        breast[:] = np.nan
    # v1.6 check-in formats: coarse = 3 levels shown as 1/3/5; single = only the mood question
    if p.checkin_format == "coarse":
        for k in items:
            items[k] = np.where(np.isnan(items[k]), np.nan, np.where(items[k] <= 2, 1, np.where(items[k] == 3, 3, 5)))
    elif p.checkin_format == "single":
        for k in items:
            if k != "mood":
                items[k][:] = np.nan
    habit = rng.choice([0, 1, 2], p=C["caffeine_habit"]["value"])
    caffeine = np.clip(habit + ((sleep_true < p.sleep_base_min - 60) & (rng.random(T) < 0.5)), 0, 2)
    past70 = np.array([np.quantile(state[max(0, t - 28):t], 0.7) if t >= 10 else np.nan for t in range(T)])
    hs = (state > past70).astype(float); flip = rng.random(T) < g(p, "checkin_layer.hard_self_flip"); hs[flip] = 1 - hs[flip]
    hs[np.isnan(past70)] = np.nan
    hard_self = np.where(checked & (rng.random(T) < g(p, "checkin_layer.hard_self_answer_rate")), hs, np.nan)
    AP = S["app"]; sig = AP["reminder_log_sd"]["value"]["adhd" if p.adhd else "no_adhd"]
    resp_min = np.exp(np.log(p.reminder_median_min) + g(p, "new_links.response_state_link") * sig * zs + rng.normal(0, sig, T))
    day.update({"checked_in": checked.astype(int), **{k: items[k] for k in ITEMS}, "overwhelm": items["overwhelm"],
                "restless_impulsive": items["restless_impulsive"], "sensory_overload": items["sensory_overload"],
                "reminder_response_min": np.where(checked, resp_min, np.nan).round(0),
                "pain": np.where(checked, pain, np.nan), "breast_tenderness": np.where(checked, breast, np.nan),
                "support_suggested": sup_sugg, "support_done": sup_done,
                "caffeine": np.where(checked, caffeine, np.nan),
                "hard_self": hard_self, "medication_taken": np.where(checked, taken, None),
                "bleeding": np.where(checked & (not male), bleed_true, None)})

    # ---- optional tests
    Tt = S["tests"]; is_test = checked & (rng.random(T) < Tt["test_day_rate"]["value"])
    practice = 1.0                                     # v1.4: practice effect removed (no source; the engine skips the first 3 runs anyway)
    def tval(key, lo, hi, noise):
        q = Tt[key]["value"]
        x = (q["base"] + (q["adhd"] if p.adhd else 0) + q["per_state_sd"] * zs + rng.normal(0, noise, T)) * practice
        return np.where(is_test, np.clip(x, lo, hi), np.nan)
    day["sart_omission_share"] = tval("sart_omission", 0, 1, 0.02).round(3)
    day["sart_commission_share"] = tval("sart_commission", 0, 1, 0.08).round(3)
    day["sart_rt_sd_ms"] = tval("sart_rt_sd_ms", 20, 400, 10).round(0)

    daily = pd.DataFrame({"person_id": p.person_id, "sex": p.sex, "day": np.arange(1, T + 1), "date": dates.date, "is_weekend": wk.astype(int), **day})
    reasons = []
    for t in range(T):
        r = []
        if not worn[t]: r.append("watch not worn")
        elif not night[t]: r.append("no night data")
        if worn[t] and n_hrv[t] == 0: r.append("no HRV reading")
        if not p.watch_has_temp: r.append("no temperature sensor")
        if not checked[t]: r.append("check-in skipped")
        reasons.append("; ".join(r))
    # rating-based hard day: same rule on her observed check-in ratings (what real data can see)
    bad = -np.nanmean(np.vstack([np.where(checked, items[k], np.nan) for k in ITEMS]), axis=0)
    hard_rated = np.full(T, np.nan)
    for t in range(T):
        past = bad[max(0, t - 28):t]; past = past[~np.isnan(past)]
        if not np.isnan(bad[t]) and len(past) >= 10:
            hard_rated[t] = float(bad[t] >= np.quantile(past, 0.8) and bad[t] > np.median(past))
    truth = pd.DataFrame({"person_id": p.person_id, "day": np.arange(1, T + 1), "state_true": state.round(3), "hard_true": hard,
                          "hard_rated": hard_rated,
                          "cycle_day": cday, "cycle_phase": phase, "cycle_window": window,
                          "illness": ill_flag.astype(int), "stress_period": stress.astype(int), "travel": travel.astype(int),
                          "alcohol": alcohol.astype(int), "dose_change": dose_change.astype(int), "intense_workout": workout.astype(int),
                          "sleep_true_min": sleep_true.round(0), "rhr_true": rhr_true.round(1),
                          "noise_true_dba": noise.round(1), "support_state_effect": sup_state.round(3),
                          "missing_reason": reasons})
    return daily, truth


def load_symptom_settings(S, root):
    """v1.7: fem-state shares (step3e) + calibrated persistence (step3f; defaults before calibration are marked)"""
    CS = S["cycle_symptoms"]
    sym = json.loads((root / CS["shares_file"]["value"]).read_text())
    cf = root / CS["calib_file"]["value"]
    sym["calib"] = json.loads(cf.read_text())["best"] if cf.exists() else {"phi_cramps": 0.8, "phi_sorebreasts": 0.9, "rho": 0.3, "uncalibrated": True}
    return sym


def generate(S, n_women=None, n_men=None, days=None, seed=None, randomise=False, root=None):
    root = Path(root) if root else HERE.parents[1]
    n_women = v(S, "run", "n_women") if n_women is None else n_women
    n_men = v(S, "run", "n_men") if n_men is None else n_men
    T = days or v(S, "run", "n_days"); seed = seed or SEED_V17
    rng = np.random.default_rng(seed); rng_dr = np.random.default_rng(seed + 1); rng_new = np.random.default_rng(seed + 2)
    global LUTEAL_CURVE, SYM17
    LUTEAL_CURVE = S["cycle"]["rhr_luteal_curve"]["value"]
    SYM17 = load_symptom_settings(S, root)
    P = make_persons(S, n_women, n_men, rng, rng_dr, randomise, rng_new)
    D, R = [], []
    base = pd.Timestamp("2025-01-01")
    for _, p in P.iterrows():
        d, r = simulate(p, S, T, rng, base + pd.Timedelta(days=int(rng.integers(0, 365))), rng_new)
        D.append(d); R.append(r)
    return P, pd.concat(D, ignore_index=True), pd.concat(R, ignore_index=True)


SEED_V16 = 20261209   # new seed for v1.6 (v1.5 used 20261203)
SEED_V17 = 20261209   # v1.7 keeps the v1.6 seed, so people match one to one (new draws use seed + 2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-women", type=int); ap.add_argument("--n-men", type=int); ap.add_argument("--days", type=int); ap.add_argument("--seed", type=int)
    ap.add_argument("--randomise", action="store_true")
    ap.add_argument("--out", default="data/synthetic/v1_7_fixed"); ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    S = load_settings(overrides=a.set)
    P, D, R = generate(S, a.n_women, a.n_men, a.days, a.seed, a.randomise)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for name, df in [("persons", P), ("daily", D), ("truth", R)]:
        df.to_csv(out / f"{name}.csv", index=False); df.to_parquet(out / f"{name}.parquet", index=False)
    (out / "run_info.json").write_text(json.dumps({"label": "SYNTHETIC", "generator": "v1.7", "randomise": a.randomise,
                                                   "n_women": int((P.sex == "female").sum()), "n_men": int((P.sex == "male").sum()),
                                                   "days": int(D.day.max()), "seed": a.seed or SEED_V17,
                                                   "overrides": a.set, "columns": {"persons": len(P.columns), "daily": len(D.columns), "truth": len(R.columns)}}, indent=1))
    print(len(P), P.shape, D.shape, R.shape)
