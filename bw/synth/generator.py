"""Brain Weather synthetic data generator, v1 (3 Dec 2026). Produces SYNTHETIC women, not real people.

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


def load_settings(path=HERE / "settings.yaml", overrides=()):
    S = yaml.safe_load(open(path))
    for o in overrides:                                   # e.g. medication.cycle_loss_in_window=0.3
        key, val = o.split("=", 1)
        a, b = key.split(".")
        S[a][b]["value"] = yaml.safe_load(val)
    return S


def v(S, a, b):
    return S[a][b]["value"]


# --------------------------------------------------------------------------------------------------- persons
def make_persons(S, n, rng):
    P = pd.DataFrame({"person_id": [f"W{i + 1:04d}" for i in range(n)]})
    P["age"] = rng.integers(18, 46, n)
    P["adhd"] = (rng.random(n) < v(S, "population", "adhd_share")).astype(int)
    med = np.full(n, "none", dtype=object)
    on = (P.adhd == 1) & (rng.random(n) < v(S, "population", "medicated_share_adhd"))
    stim = rng.random(n) < v(S, "population", "stimulant_share_of_medicated")
    med[on & stim] = "stimulant"; med[on & ~stim] = "non-stimulant"
    P["medication"] = med
    c = v(S, "population", "contraception")
    P["contraception"] = rng.choice(list(c), n, p=list(c.values()))
    q = S["questionnaires"]
    for col, key, hi in [("asrs18_total", "asrs18", 72), ("wurs_total", "wurs", 100)]:
        mu = np.where(P.adhd == 1, q[key]["value"]["adhd"][0], q[key]["value"]["no_adhd"][0])
        sd = np.where(P.adhd == 1, q[key]["value"]["adhd"][1], q[key]["value"]["no_adhd"][1])
        P[col] = np.clip(np.round(rng.normal(mu, sd)), 0, hi).astype(int)
    P["watch_has_temp"] = (rng.random(n) < v(S, "population", "watch_has_temp_share")).astype(int)
    # ---- hidden
    P["presentation"] = np.where(P.adhd == 1, np.where(rng.random(n) < v(S, "population", "inattentive_share_adhd"),
                                                       "inattentive", "combined"), "none")
    cy = S["cycle"]
    P["cycle_len_mean"] = np.clip(rng.normal(*cy["cycle_len_mean"]["value"], n), *cy["cycle_len_mean"]["clip"]).round(1)
    P["cycle_len_sd"] = rng.uniform(*cy["cycle_len_sd"]["value"], n).round(2)
    P["period_len"] = np.clip(np.round(rng.normal(*cy["period_len"]["value"], n)), *cy["period_len"]["clip"]).astype(int)
    P["luteal_len"] = np.clip(np.round(rng.normal(*cy["luteal_days"]["value"], n)), *cy["luteal_days"]["clip"]).astype(int)
    natural = P.contraception.isin(["none", "copper_iud"])
    p_resp = np.where(P.adhd == 1, v(S, "population", "responder_share_adhd"), v(S, "population", "responder_share_no_adhd"))
    P["cyclical_responder"] = (natural & (rng.random(n) < p_resp)).astype(int)
    w = v(S, "population", "responder_window_probs")
    P["responder_window"] = np.where(P.cyclical_responder == 1, rng.choice(list(w), n, p=list(w.values())), "none")
    P["responder_effect_sd"] = np.where(P.cyclical_responder == 1, rng.uniform(*v(S, "population", "responder_effect_sd"), n), 0).round(2)
    for col, key in [("pmdd", "pmdd_share"), ("depression", "depression_share"), ("anxiety", "anxiety_share")]:
        sh = v(S, "population", key)
        p = np.where(P.adhd == 1, sh["adhd"], sh["no_adhd"])
        P[col] = (rng.random(n) < p).astype(int)
    P.loc[~natural, "pmdd"] = 0
    b = S["baselines"]
    z1, z2 = rng.normal(size=n), rng.normal(size=n)
    r = b["rhr_hrv_person_corr"]["value"]
    P["rhr_base"] = (b["rhr"]["value"][0] + b["rhr"]["value"][1] * z1).round(1)
    P["hrv_base"] = (b["hrv_sdnn_median"]["value"] * np.exp(b["hrv_log_sd"]["value"] * (r * z1 + math.sqrt(1 - r * r) * z2))).round(1)
    P["sleep_base_min"] = rng.normal(*b["sleep_min"]["value"], n).round(0)
    P["onset_base_h"] = (rng.normal(*b["onset_h"]["value"], n) + np.where(P.adhd == 1, v(S, "adhd_effects", "onset_shift_h"), 0)).round(2)
    P["steps_base"] = (b["steps_median"]["value"] * np.exp(rng.normal(0, b["steps_log_sd"]["value"], n))).round(0)
    P["state_carryover"] = np.clip(rng.normal(v(S, "links", "state_ar_phi"), 0.10, n), 0, 0.7).round(2)
    P["scale_style"] = np.where(rng.random(n) < v(S, "checkin_layer", "narrow_scale_share"), "narrow", "full")
    P["checkin_rate"] = rng.beta(*v(S, "checkin_layer", "checkin_rate"), n).round(3)
    P["engagement_decay"] = np.clip(rng.normal(v(S, "checkin_layer", "decline_per_week"), v(S, "checkin_layer", "decline_sd_between"), n), 0, None).round(4)
    P["wear_rate"] = rng.beta(*v(S, "watch_layer", "wear_rate"), n).round(3)
    adh = np.clip(rng.normal(*v(S, "medication", "adherence"), n), 0.4, 1.0).round(3)
    P["med_adherence"] = np.where(P.medication != "none", adh, np.nan)
    return P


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
    if p.contraception == "pill":                          # withdrawal bleed every 28 days, no phases
        off = int(rng.integers(0, 28))
        for t in range(T):
            if (t + off) % 28 < 4:
                bleed[t] = "flow"
        return cday, to_next, phase, window, bleed
    if p.contraception == "hormonal_iud":
        bleed[rng.random(T) < 0.05] = "spotting"
        return cday, to_next, phase, window, bleed
    plen = p.period_len + (1 if p.contraception == "copper_iud" else 0)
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


def simulate(p, S, T, rng, start_date):
    dates = pd.date_range(start_date, periods=T, freq="D")
    wk = np.asarray(dates.dayofweek >= 5, dtype=float)
    cday, to_next, phase, window, bleed_true = cycle_calendar(p, rng, T, S)
    natural = p.contraception in ("none", "copper_iud")
    lut = luteal_shape(np.nan_to_num(to_next, nan=99), int(p.luteal_len)) if natural else np.zeros(T)
    cy, E, A, M, L = S["cycle"], S["events"], S["adhd_effects"], S["medication"], S["links"]

    # ---- events
    ill, ill_st = episodes(rng, T, E["illness"]["rate"], E["illness"]["duration"])
    stress, _ = episodes(rng, T, E["stress_period"]["rate"], E["stress_period"]["duration"])
    travel, trips = episodes(rng, T, E["travel"]["rate"], E["travel"]["duration"])
    alcohol = rng.random(T) < E["alcohol"]["rate"]
    workout = rng.random(T) < E["intense_workout"]["rate"]
    dose_change = np.zeros(T, bool)
    if p.medication != "none" and rng.random() < v(S, "medication", "dose_changes_per_180d") * T / 180:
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
    loss = M["cycle_loss_in_window"]["value"]
    relief = dose * M["state_relief_on_dose"]["value"] * np.where(in_resp_window, 1 - loss, 1.0)

    # ---- hidden state
    mu = (A["state_mean_shift"]["value"] if p.adhd else 0) + (A["comorbid_depression_state"]["value"] if p.depression else 0) \
        + (A["comorbid_anxiety_state"]["value"] if p.anxiety else 0)
    sd = A["state_noise_mult"]["value"] if (p.depression or p.anxiety) else 1.0   # Lit: instability tracks depression/anxiety
    c = np.where(in_resp_window, p.responder_effect_sd, 0.0)
    if p.pmdd:
        c = c + np.where(window == "week_before", A["pmdd_week_before_state"]["value"], 0.0)
    WR = S["weekly_rhythm"]["value"]; dow = dates.dayofweek.values
    def weekly(f, scale):
        """personal weekday routine: share f of within-person variance, calibrated to the real 7-day r"""
        prof = rng.normal(0, 1, 7); prof = prof - prof.mean()
        return np.sqrt(f / (1 - f)) * scale * prof[dow]
    drive = weekly(WR["state"], sd) + mu + c + ill_state + stress * E["stress_period"]["state"] + workout * E["intense_workout"]["state"] \
        + wk * S["weekend"]["state"]["value"] + relief + np.roll(dose_change, 0) * 0.3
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
        + alc_next * E["alcohol"]["rhr"] + (dose * M["rhr_bpm_on_dose"]["value"] if stim else 0) + L["rhr_per_sd"]["value"] * zs
    hrv_noise = ar1(rng, T, *W["hrv_log"]["value"]); hrv_noise = hrv_noise + weekly(WR["hrv"], hrv_noise.std())
    hrv_log = np.log(p.hrv_base) + hrv_noise + np.log1p(np.clip(hrv_lut * lut, -0.5, 0.5)) \
        + L["rhr_hrv_within_log_per_bpm"]["value"] * rhr_ar \
        + stress * np.log1p(E["stress_period"]["hrv_rel"]) + alc_next * np.log1p(E["alcohol"]["hrv_rel"]) \
        + wo_next * np.log1p(E["intense_workout"]["hrv_rel_next"]) - 0.02 * ill_rhr
    hrv_true = np.exp(hrv_log)
    sl_noise = ar1(rng, T, *W["sleep_min"]["value"]); sl_noise = sl_noise + weekly(WR["sleep_min"], sl_noise.std())
    sleep_true = np.clip(p.sleep_base_min + sl_noise + wk * S["weekend"]["sleep_min"]["value"]
                         + ill_sleep + stress * E["stress_period"]["sleep"] + L["sleep_min_per_sd"]["value"] * zs, 120, 900)
    on_noise = ar1(rng, T, *W["onset_h"]["value"]); on_noise = on_noise + weekly(WR["onset_h"], on_noise.std())
    onset = p.onset_base_h + on_noise + wk * S["weekend"]["onset_h"]["value"] + trip_onset \
        + stress * E["stress_period"]["onset"]          # v1.4: no dose effect on bedtime (no adult value found)
    eff_noise = ar1(rng, T, *W["sleep_eff"]["value"]); eff_noise = eff_noise + weekly(WR["sleep_eff"], eff_noise.std())
    eff = np.clip(S["baselines"]["sleep_eff"]["value"][0] + rng.normal(0, S["baselines"]["sleep_eff"]["value"][1])
                  + (A["sleep_eff_shift"]["value"] if p.adhd else 0) + eff_noise + ill_eff
                  + alc_next * E["alcohol"]["eff"], 50, 100)
    st_noise = ar1(rng, T, *W["steps_log"]["value"]); st_noise = st_noise + weekly(WR["steps"], st_noise.std())
    steps = np.exp(np.log(p.steps_base) + st_noise + travel * np.log1p(E["travel"]["steps_rel"])
                   + L["steps_log_per_sd"]["value"] * zs) + ill_steps + workout * E["intense_workout"]["steps"]
    steps = np.clip(steps, 0, None)
    AC = S["activity"]
    active = np.clip(steps / 1000 * AC["active_per_1000_steps"]["value"] + workout * E["intense_workout"]["active"]
                     + rng.normal(0, AC["active_noise_min"]["value"], T), 0, None)
    sedentary = np.clip(1440 - sleep_true - active - rng.normal(AC["sedentary_offset_min"]["value"], 60, T), 0, None)
    tp_noise = ar1(rng, T, *W["temp"]["value"]); tp_noise = tp_noise + weekly(WR["temp"], tp_noise.std())
    temp = tp_noise + cy["temp_luteal_c"]["value"] * (lut > 0) * (1 if natural else 0) + 0.2 * (ill_rhr > 0.5)

    # ---- watch layer
    WL = S["watch_layer"]
    p_wear = np.clip(p.wear_rate - WL["wear_drop_hard_day"]["value"] * np.nan_to_num(hard) - travel * E["travel"]["wear_drop"], 0, 1)
    worn = rng.random(T) < p_wear
    night = worn & (rng.random(T) < WL["night_wear"]["value"])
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
    items = {k: np.full(T, np.nan) for k in ITEMS + ["overwhelm"]}
    last = None
    for t in range(T):
        if not checked[t]:
            continue
        if last is not None and rng.random() < copy_p:
            for k in items:
                items[k][t] = items[k][last]
        else:
            for k in ITEMS:
                items[k][t] = 1 + int(np.sum(-0.8 * zs[t] + rng.normal(0, C["item_noise_sd"]["value"]) > cuts))
            items["overwhelm"][t] = 1 + int(np.sum(-0.8 * (zs[t] + 0.5 * stress[t]) + rng.normal(0, C["item_noise_sd"]["value"]) > cuts))
        last = t
    pain = np.zeros(T)
    per13 = (window == "period_1_3")
    rp = rng.random(T)
    PN = S["pain"]["value"]
    d48 = (cday >= 4) & (cday <= 8)
    def pick(key):
        s_, m_ = PN[key]["strong"], PN[key]["mild"]
        return np.where(rp < s_, 2, np.where(rp < s_ + m_, 1, 0))
    pain = np.where(per13, pick("period_days_1_3"), np.where(d48, pick("days_4_8"), pick("other")))
    habit = rng.choice([0, 1, 2], p=C["caffeine_habit"]["value"])
    caffeine = np.clip(habit + ((sleep_true < p.sleep_base_min - 60) & (rng.random(T) < 0.5)), 0, 2)
    past70 = np.array([np.quantile(state[max(0, t - 28):t], 0.7) if t >= 10 else np.nan for t in range(T)])
    hs = (state > past70).astype(float); flip = rng.random(T) < C["hard_self_flip"]["value"]; hs[flip] = 1 - hs[flip]
    hs[np.isnan(past70)] = np.nan
    hard_self = np.where(checked & (rng.random(T) < C["hard_self_answer_rate"]["value"]), hs, np.nan)
    day.update({"checked_in": checked.astype(int), **{k: items[k] for k in ITEMS}, "overwhelm": items["overwhelm"],
                "pain": np.where(checked, pain, np.nan), "caffeine": np.where(checked, caffeine, np.nan),
                "hard_self": hard_self, "medication_taken": np.where(checked, taken, None),
                "bleeding": np.where(checked, bleed_true, None)})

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

    daily = pd.DataFrame({"person_id": p.person_id, "day": np.arange(1, T + 1), "date": dates.date, "is_weekend": wk.astype(int), **day})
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
                          "sleep_true_min": sleep_true.round(0), "rhr_true": rhr_true.round(1), "missing_reason": reasons})
    return daily, truth


def generate(S, n=None, days=None, seed=None):
    n = n or v(S, "run", "n_women"); T = days or v(S, "run", "n_days"); seed = seed or v(S, "run", "seed")
    rng = np.random.default_rng(seed)
    global LUTEAL_CURVE
    LUTEAL_CURVE = S["cycle"]["rhr_luteal_curve"]["value"]
    P = make_persons(S, n, rng)
    D, R = [], []
    base = pd.Timestamp("2025-01-01")
    for _, p in P.iterrows():
        d, r = simulate(p, S, T, rng, base + pd.Timedelta(days=int(rng.integers(0, 365))))
        D.append(d); R.append(r)
    return P, pd.concat(D, ignore_index=True), pd.concat(R, ignore_index=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int); ap.add_argument("--days", type=int); ap.add_argument("--seed", type=int)
    ap.add_argument("--out", default="data_synth/v1"); ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    S = load_settings(overrides=a.set)
    P, D, R = generate(S, a.n, a.days, a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for name, df in [("persons", P), ("daily", D), ("truth", R)]:
        df.to_csv(out / f"{name}.csv", index=False); df.to_parquet(out / f"{name}.parquet", index=False)
    (out / "run_info.json").write_text(json.dumps({"label": "SYNTHETIC", "n_women": len(P), "days": int(D.day.max()), "seed": a.seed or v(S, "run", "seed"),
                                                   "overrides": a.set, "columns": {"persons": len(P.columns), "daily": len(D.columns), "truth": len(R.columns)}}, indent=1))
    print(len(P), P.shape, D.shape, R.shape)
