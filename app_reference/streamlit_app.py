"""Brain Weather v1.5 - research demo app.

v1.6 (29 Nov 2026): personal cycle pattern (bw/cycle_pattern.py, phase 17) replaces the v1.4 cycle map; check-in
context items overwhelm, pain, caffeine (kept out of the harder-day score); "What came with your harder days".
v1.5 (28 Nov 2026): cycle-adjusted "today vs your usual" (her own usual resting HR, HRV and wrist temperature in the
current half of the cycle; phase 13); ADHD screening section (ASRS 6-question screener via the official form, model
estimate from ASRS / WURS totals trained on HYPERAKTIV with re-scaling to a chosen setting, phase 15/15b; open
shortened SART tap test as a component in app/components/sart); screening page in the doctor PDF.

v1.4 extension: "Health check" flags (bw/flags.py) - guideline rules (FIGO cycles, C-PASS premenstrual pattern, NICE
heart rate after a dose change, NICE home blood pressure, AASM sleep), validated questionnaires (PHQ-8, GAD-7),
calibrated OpenMHC models (sleep disorder, high blood pressure) and Apple's own heart alerts. Suggestions only.

v1.4 changes: "today vs your usual" is the main view; forecasts are experimental and off by default; check-in adds
starting tasks, ADHD medication and bleeding; support options are randomised with fixed probabilities (50% none)
instead of a bandit, every assigned day counts (intention-to-treat), and a short rating 2-4 h later is the main outcome.

Run:  streamlit run app/streamlit_app.py      (from the brain_weather folder)
Data stays on this computer. Check-ins and support learning are saved in app/user_data/.

v1.3 changes (after external review): plain-language reasons with personal baselines, honest confidence and
missing-data notes, forecasts can be switched off (nocebo risk), support picker with a "no suggestion" option and
an outcome-based reward from the next check-in instead of button taps.
"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "app_reference"))
import numpy as np, pandas as pd
import streamlit as st
import joblib
from bw.features import complete_days, rolling_z, add_lags, WEARABLE
from bw.models import apply_platt
from bw.engine import attention_tests, context_links
from bw import cycle_pattern as CP
from bw import flags as FL
from health_import import parse_health_export, synthetic_demo
from report_pdf import build_report

USER = ROOT / "app_reference" / "user_data"; USER.mkdir(exist_ok=True)
MODEL_PATH = ROOT / "models" / "app_model_v1_1.joblib"
if not MODEL_PATH.exists():
    MODEL_PATH = ROOT / "models" / "app_model_v1.joblib"
NONE = "No suggestion today"
ACTIVE = ["Breathing exercise (2 minutes, 4-6 breaths per minute)",
          "Focus sprint (10-minute timer: start one small task)"]
ARMS = ACTIVE + [NONE]
TESTED = ("In testing on public data, these warnings were only slightly better than guessing for a single person, "
          "and most of that came from people's own check-ins, not from the watch.")

st.set_page_config(page_title="Brain Weather v1.4", layout="wide")
st.title("Brain Weather · v1.4 research demo")
st.caption("A personal, cycle-aware wearable companion for understanding daily wellbeing with ADHD. "
           "Research prototype, not a medical device.")

# ------------------------------------------------------------------ data
src = st.sidebar.radio("Data source", ["Synthetic demo person", "My Apple Health export"], key="src")
show_forecast = st.sidebar.toggle("Show experimental forecasts", value=False, key="show_fc",
                                  help="Off by default: forecasts are not yet validated for women with ADHD.")
if src == "My Apple Health export":
    up = st.sidebar.file_uploader("export.zip or export.xml", type=["zip", "xml"], key="upload")
    if up is None:
        st.info("Export on iPhone: Health app → your profile picture → Export All Health Data. Then upload export.zip here.")
        st.stop()
    @st.cache_data(show_spinner="Reading your Health export…")
    def _parse(b): return parse_health_export(b)
    daily = _parse(up.getvalue()); person = "me"
else:
    daily = synthetic_demo(); person = "demo"
    # synthetic check-in score = minus the mean of the synthetic check-in items (same rule as a real check-in)
    daily["badness"] = -daily[["mood", "calm", "energy", "focus", "task_start"]].mean(axis=1)
    st.sidebar.caption("Synthetic example person (generated, not real data).")

with st.sidebar.expander("About you (for the health check)"):
    age = st.number_input("Age", 16, 90, 30, key="age")
    sex = st.radio("Sex", ["Female", "Male"], index=0, horizontal=True, key="sex")
    dose_change = st.date_input("Last ADHD medication dose change (optional)", value=None, key="dose_change")

ck_path = USER / f"checkins_{person}.csv"
CK_COLS = ["date", "badness", "mood", "calm", "energy", "focus", "task_start", "medication", "bleeding", "hard_self",
           "overwhelm", "pain", "caffeine"]
checkins = pd.read_csv(ck_path, parse_dates=["date"]) if ck_path.exists() else pd.DataFrame(columns=CK_COLS)
for c in CK_COLS:
    if c not in checkins:
        checkins[c] = np.nan
sp_path = USER / f"support_{person}.json"
state = json.loads(sp_path.read_text()) if sp_path.exists() else {}
state.setdefault("log", [])

# ------------------------------------------------------------------ check-in (+ next-day outcome for yesterday's option)
with st.sidebar.form("checkin"):
    st.subheader("Today's check-in")
    c_date = st.date_input("Day", value=pd.Timestamp.today().date(), key="ck_date")
    mood = st.slider("Mood (1 low – 5 great)", 1, 5, 3, key="ck_mood")
    calm = st.slider("Calm (1 very stressed – 5 relaxed)", 1, 5, 3, key="ck_calm")
    energy = st.slider("Energy (1 exhausted – 5 fresh)", 1, 5, 3, key="ck_energy")
    focus = st.slider("Focus (1 scattered – 5 sharp)", 1, 5, 3, key="ck_focus")
    task = st.slider("Starting tasks (1 stuck – 5 easy)", 1, 5, 3, key="ck_task")
    # v1.6 context items: kept OUT of the harder-day score (the score stays as tested); used to show what came with
    # her harder days (pain, caffeine, overwhelm can explain a hard day that has nothing to do with the cycle)
    over = st.slider("Overwhelm (1 very overwhelmed – 5 not at all)", 1, 5, 3, key="ck_over")
    pain = st.radio("Pain today (cramps, headache, other)", ["None", "Mild", "Strong"], index=0, horizontal=True, key="ck_pain")
    caf = st.radio("Caffeine drinks today", ["0", "1-2", "3+"], index=1, horizontal=True, key="ck_caf")
    med = st.radio("ADHD medication today", ["Full dose", "Reduced", "Skipped", "Extra", "Not on medication"],
                   index=4, horizontal=True, key="ck_med")
    bleed = st.radio("Period / bleeding today", ["None", "Spotting", "Flow"], index=0, horizontal=True, key="ck_bleed")
    tried = st.radio("Did you try yesterday's suggestion?", ["Yes", "No", "There was none"], index=2, key="ck_tried")
    hard_self = st.radio("Was today harder than a usual day for you?", ["Yes", "No", "Not sure"], index=2,
                         horizontal=True, key="ck_hard")
    if st.form_submit_button("Save check-in"):
        bad = -np.mean([mood, calm, energy, focus, task])
        row = pd.DataFrame([{"date": pd.Timestamp(c_date), "badness": bad, "mood": mood, "calm": calm, "energy": energy,
                             "focus": focus, "task_start": task, "medication": med, "bleeding": bleed,
                             "hard_self": {"Yes": 1, "No": 0}.get(hard_self), "overwhelm": over,
                             "pain": {"None": 0, "Mild": 1, "Strong": 2}[pain], "caffeine": {"0": 0, "1-2": 1, "3+": 2}[caf]}])   # her own label (box 5b: corrections)
        usual = checkins["badness"].median() if checkins["badness"].notna().sum() >= 5 else -3.0
        checkins = pd.concat([checkins[checkins["date"] != pd.Timestamp(c_date)], row]).sort_values("date")
        checkins.to_csv(ck_path, index=False)
        pend = state.get("pending")
        if pend and pd.Timestamp(pend["date"]) < pd.Timestamp(c_date):
            # intention-to-treat: every assigned day counts, whether or not the option was tried (tried is logged
            # separately as engagement). Next-day check-in is a secondary outcome; the primary one is the short
            # rating a few hours after the suggestion (see "Support for today").
            pend.update({"next_day_ok": int(bad <= usual), "tried": tried})
            state["log"].append(pend)
            state["pending"] = None
            sp_path.write_text(json.dumps(state))
        st.success("Saved")
if len(checkins):
    daily = daily.drop(columns=["badness"], errors="ignore").merge(checkins, on="date", how="left") if src != "Synthetic demo person" \
        else daily.set_index("date").combine_first(checkins.set_index("date")).reset_index()
if "badness" not in daily:
    daily["badness"] = np.nan
if "bleeding" in daily:   # bleeding logged in the check-in also counts as a menstruation day
    logged = daily["bleeding"].isin(["Spotting", "Flow"]).astype(int)
    daily["menstruating"] = np.maximum(daily["menstruating"].fillna(0).astype(int), logged) \
        if "menstruating" in daily else logged

# ------------------------------------------------------------------ features + model
daily["date"] = pd.to_datetime(daily["date"]).dt.normalize()
d = complete_days(daily)
d = rolling_z(d, [c for c in WEARABLE if c in d and d[c].notna().any()])
zc = [c for c in d.columns if c.endswith("_z")]
d = add_lags(d, zc)
hist = d["badness"].dropna()
d["checkin_z"] = (d["badness"] - hist.mean()) / (hist.std() or 1.0) if len(hist) >= 5 else np.nan
if not MODEL_PATH.exists():
    st.error("Model not found. Run: python scripts/phase4b_validated.py"); st.stop()
bundle = joblib.load(MODEL_PATH); model, feats = bundle["model"], bundle["features"]
gate, alert_thr = bundle.get("gate", 0.5), bundle.get("alert", 0.4)
for f in feats:
    if f not in d:
        d[f] = np.nan
d["risk"] = model.predict_proba(d[feats])[:, 1]
if "platt_ab" in bundle:
    d["risk"] = apply_platt(d["risk"].values, bundle["platt_ab"])
d["alert"] = (d["risk"] >= gate).astype(int)
days_hist = int(d["rhr"].notna().sum()) if "rhr" in d else 0
last = d.tail(1)


def usual(col, n=28):
    s = d[col].iloc[-(n + 1):-1].dropna() if col in d else pd.Series(dtype=float)
    return s.mean() if len(s) >= 5 else np.nan


def sentence(f):
    """Plain-language reason for a feature, comparing with the person's own recent normal."""
    base = f.replace("_m3", "")
    val = last[f].iloc[0] if f in last else np.nan
    if pd.isna(val):
        return None
    direction = "higher" if val > 0 else "lower"
    span = "over the last 3 days" if f.endswith("_m3") else "today"
    if base == "rhr_z":
        return f"Your resting heart rate has been {direction} than your usual level {span} (usual: {usual('rhr'):.0f} bpm)."
    if base == "sleep_min_z":
        now = last["sleep_min"].iloc[0] / 60 if pd.notna(last["sleep_min"].iloc[0]) else np.nan
        u = usual("sleep_min") / 60
        if f.endswith("_m3"):
            return f"You have slept {'more' if val > 0 else 'less'} than usual over the last 3 nights (usual: {u:.1f} h)."
        return f"You slept {now:.1f} h last night; your usual is {u:.1f} h."
    if base == "steps_z":
        return f"You were {'more' if val > 0 else 'less'} active than usual {span} (usual: {usual('steps'):,.0f} steps)."
    if base == "active_min_z":
        return f"Your exercise minutes were {'above' if val > 0 else 'below'} your usual {span}."
    if f == "checkin_z":
        return f"You rated today as {'harder' if val > 0 else 'easier'} than your usual day."
    if f == "dow":
        return "Your usual pattern for this day of the week."
    return None


def cycle_adjusted_usual(d, min_days=8):
    """Her own usual level in the current half of the cycle (phase 13: resting HR +2.5 bpm, HRV -4.6 ms, wrist
    temperature +0.14 °C in the second half for the typical woman, fem-state, 43 women). First half = cycle days up
    to her average cycle length minus 14 (calendar estimate of ovulation), second half = after that. Uses only her
    past days from completed cycles; needs >= 2 logged period starts and >= min_days in each half."""
    if "menstruating" not in d or not d["menstruating"].eq(1).any():
        return {}
    m = d["menstruating"].fillna(0)
    starts = list(d.loc[(m == 1) & (m.shift(1, fill_value=0) == 0), "date"])
    if len(starts) < 2:
        return {}
    L = float(np.mean([(b - a).days for a, b in zip(starts[:-1], starts[1:])]))
    last_start = d["date"].where(d["date"].isin(starts)).ffill()
    cday = (d["date"] - last_start).dt.days + 1
    half = np.where(cday > L - 14, "second", "first")
    past = (d["date"] < starts[-1]) & cday.notna()      # completed cycles only (days before the first start: unknown)
    out = {}
    for col in ["rhr", "hrv", "temp_night"]:
        if col not in d:
            continue
        v = d[col]
        a, b = v[past & (half == "first")].dropna(), v[past & (half == "second")].dropna()
        if len(a) >= min_days and len(b) >= min_days:
            now_half = half[-1]
            out[col] = {"expected": float((a if now_half == "first" else b).tail(60).mean()),
                        "first": float(a.tail(60).mean()), "second": float(b.tail(60).mean())}
    if out:
        out["_half"] = half[-1]
    return out


def missing_notes():
    notes = []
    for col, txt in [("sleep_min", "no sleep data last night"), ("rhr", "no resting heart rate today"),
                     ("steps", "no step data today"), ("badness", "no check-in today")]:
        if col not in last or pd.isna(last[col].iloc[0]):
            notes.append(txt)
    return notes


# ------------------------------------------------------------------ today vs your usual (main view since v1.4)
st.subheader("Today vs your usual")
if days_hist < 14:
    st.info(f"Building your personal baseline: {days_hist} of 14 days.")
else:
    lines = []
    if "sleep_min" in last and pd.notna(last["sleep_min"].iloc[0]) and pd.notna(usual("sleep_min")):
        lines.append(f"Sleep last night: {last['sleep_min'].iloc[0]/60:.1f} h (your usual: {usual('sleep_min')/60:.1f} h)")
    adj = cycle_adjusted_usual(d)
    for col, nice, unit, fmt in [("rhr", "Resting heart rate", "bpm", "{:.0f}"), ("hrv", "Heart rate variability", "ms", "{:.0f}"),
                                 ("temp_night", "Wrist temperature (change)", "°C", "{:+.2f}")]:
        if col in last and pd.notna(last[col].iloc[0]) and pd.notna(usual(col)):
            txt = f"{nice}: {fmt.format(last[col].iloc[0])} {unit} (your usual: {fmt.format(usual(col))} {unit}"
            if col in adj:
                txt += f"; your usual in this half of your cycle: {fmt.format(adj[col]['expected'])} {unit}"
            lines.append(txt + ")")
    if adj:
        lines.append(f"Cycle note: you are in the {adj['_half']} half of your cycle. "
                     + ("Before the period, resting heart rate is usually a little higher and HRV lower (in 43 women in "
                        "research data: +2.5 bpm and −4.6 ms, typical woman). A change of that size is your cycle, not a warning."
                        if adj["_half"] == "second" else
                        "After the period starts, resting heart rate usually drops back to its lower level."))
    if "steps" in last and pd.notna(last["steps"].iloc[0]) and pd.notna(usual("steps")):
        lines.append(f"Steps: {last['steps'].iloc[0]:,.0f} (your usual: {usual('steps'):,.0f})")
    if "menstruating" in d and d["menstruating"].eq(1).any():
        mz = d["menstruating"].fillna(0)
        starts = d.loc[(mz == 1) & (mz.shift(1, fill_value=0) == 0), "date"]
        cd_now = (d['date'].iloc[-1] - starts.iloc[-1]).days + 1
        lines.append(f"Cycle: day {cd_now} since your last period started")
        # personal cycle pattern (v1.6, phase 17, bw/cycle_pattern.py): replaces the v1.4 cycle map. Tested: does she
        # have cycle days that are reliably harder FOR HER (period days included)? Silent unless her data shows it.
        pat = CP.personal_pattern(d["badness"], CP.cycle_frame(d["date"], list(starts)))
        if not pat["available"]:
            lines.append(f"Your cycle pattern: not checked yet (needs {pat['waiting_for']}).")
        elif pat["pattern_found"]:
            L = float(np.mean(np.diff(starts.values).astype("timedelta64[D]").astype(float))) if len(starts) >= 2 else 28.0
            w_tom = CP.windows(pd.Series([cd_now + 1.0]), pd.Series([L - cd_now])).iloc[0]
            lines.append(pat["note"] + (f" Tomorrow falls in that window: worth planning a lighter day."
                                        if w_tom == pat["hardest_window"] else ""))
        else:
            lines.append("Your cycle pattern: no reliable pattern in your check-ins so far. That is common: in a study of "
                         "adults with ADHD about half showed one (Eisenlohr-Moul et al. 2026, preprint).")
    for ln in lines or ["Not enough recent data to compare today with your usual."]:
        st.markdown(f"- {ln}")
    cl = context_links(d)
    if cl.get("available"):
        st.markdown("**What came with your harder days** (" + cl["harder_day_definition"] + ")")
        for it in cl["items"].values():
            st.markdown(f"- {it['name']}: {it['share_on_harder_days']:.0%} of harder days vs "
                        f"{it['share_on_other_days']:.0%} of other days")
        st.caption(cl["note"])
    if missing_notes():
        st.caption("Missing: " + ", ".join(missing_notes()) + ".")

c1, c2 = st.columns([1.2, 1])
with c1:
    st.subheader("Tomorrow (experimental)")
    if not show_forecast:
        st.info("Experimental forecasts are off. Switch them on in the sidebar.")
    elif days_hist < 14:
        st.info(f"Building your personal baseline: {days_hist} of 14 days. No forecasts yet.")
    else:
        p = float(last["risk"].iloc[0])
        # confidence gate (phase 16): speak only on HER 10% highest-risk evenings; otherwise stay silent
        past = d["risk"].iloc[:-1][d["badness"].iloc[:-1].notna()].dropna()
        personal_thr = float(past.quantile(0.9)) if len(past) >= 20 else None
        today_s = str(pd.Timestamp.today().date())
        state.setdefault("warnings", [])
        if personal_thr is None:
            st.info(f"Learning your range: {len(past)} of 20 check-in days. The app stays silent until then.")
        elif p >= personal_thr:
            st.warning("Heads-up for planning: tomorrow may be harder than usual for you. "
                       "Consider a lighter morning or an earlier night.")
            st.caption("This appears only on your 10% highest-risk evenings (about once in 10 days). In research data, "
                       "a warning like this was followed by a harder day 30–46% of the time, against 21–31% on an "
                       "average day (check-in model, 4 datasets). So it is a nudge, not a prediction.")
            if today_s not in [w["date"] for w in state["warnings"]]:
                state["warnings"].append({"date": today_s, "risk": round(p, 3)}); sp_path.write_text(json.dumps(state))
            if st.button("This doesn't fit how I feel", key="fc_wrong"):
                for w in state["warnings"]:
                    if w["date"] == today_s:
                        w["disagree_now"] = 1
                sp_path.write_text(json.dumps(state)); st.success("Noted. Tomorrow's check-in will tell us who was right.")
        else:
            st.success("No warning: tomorrow looks within your usual range.")
        # her own labels (check-in question "Was today harder than usual?") vs the app's past warnings
        if state["warnings"] and "hard_self" in d:
            lab = d.set_index(d["date"].dt.strftime("%Y-%m-%d"))["hard_self"]
            nxt = [lab.get(str((pd.Timestamp(w["date"]) + pd.Timedelta(days=1)).date())) for w in state["warnings"]]
            known = [x for x in nxt if pd.notna(x)]
            if known:
                st.caption(f"Your record: after {len(known)} warning(s), you marked {int(sum(known))} next day(s) as harder.")
        try:
            import shap
            sv = shap.TreeExplainer(model).shap_values(last[feats]) if hasattr(model, "booster_") else \
                 (last[feats].fillna(0).values * model.m.coef_)
            sv = sv[1] if isinstance(sv, list) else sv
            contrib = pd.Series(np.ravel(sv), index=feats).sort_values(ascending=False)
            reasons = [sentence(f) for f, v in contrib.items() if v > 0]
            reasons = [r for r in reasons if r][:3]
            if reasons:
                st.markdown("**What changed:**")
                for r in reasons:
                    st.markdown(f"- {r}")
        except Exception as e:
            st.caption(f"Explanation unavailable: {e}")
        miss = missing_notes()
        conf = "low" if (len(miss) >= 2 or days_hist < 28) else "limited"
        st.caption(f"How sure: {conf}. {TESTED}" + (f" Missing: {', '.join(miss)}." if miss else ""))
with c2:
    st.subheader("Support for today")
    today = str(pd.Timestamp.today().date())
    pend = state.get("pending")
    if not pend or pend.get("date") != today:
        # fixed-probability micro-randomisation (Klasnja et al. 2015): 50% no suggestion, 25% each active option
        u = np.random.default_rng().random()
        pend = {"date": today, "arm": NONE if u < 0.5 else ACTIVE[int(u >= 0.75)], "p_assigned": 0.5 if u < 0.5 else 0.25}
        state["pending"] = pend; sp_path.write_text(json.dumps(state))
    st.markdown(f"**{pend['arm']}**")
    with st.form("proximal"):
        prox = st.slider("2–4 hours later: how manageable does right now feel? (1 not at all – 5 very)", 1, 5, 3, key="prox")
        if st.form_submit_button("Save rating"):
            pend["proximal"] = int(prox); state["pending"] = pend; sp_path.write_text(json.dumps(state))
            st.success("Saved")
    st.caption("Options are assigned at random, half of the days with no suggestion, so the app can fairly test "
               "whether a suggestion helps. Every assigned day counts, whether or not you tried it.")
    logd = pd.DataFrame(state["log"] + ([pend] if "proximal" in pend else []))
    if len(logd) and "proximal" in logd:
        s = logd.groupby("arm")["proximal"].agg(["mean", "count"])
        st.caption("Ratings so far: " + "; ".join(f"{a.split(' (')[0]}: {r['mean']:.1f} ({int(r['count'])} days)"
                                                 for a, r in s.iterrows()))

# ------------------------------------------------------------------ history
st.subheader("Last 60 days")
show = d.set_index("date").tail(60)
cols = st.columns(3)
if show_forecast:
    cols[0].markdown("Estimated chance of a harder day"); cols[0].line_chart(show["risk"], height=180)
else:
    cols[0].markdown("Your check-ins (higher = harder)"); cols[0].line_chart(show["badness"], height=180)
if "sleep_min" in show:
    cols[1].markdown("Sleep (hours)"); cols[1].line_chart(show["sleep_min"] / 60, height=180)
if "rhr" in show:
    cols[2].markdown("Resting heart rate"); cols[2].line_chart(show["rhr"], height=180)

# ------------------------------------------------------------------ health check (v1.4 extension, bw/flags.py)
PHQ8 = ["Little interest or pleasure in doing things", "Feeling down, depressed, or hopeless",
        "Trouble falling or staying asleep, or sleeping too much", "Feeling tired or having little energy",
        "Poor appetite or overeating",
        "Feeling bad about yourself, or that you are a failure or have let yourself or your family down",
        "Trouble concentrating on things, such as reading the newspaper or watching television",
        "Moving or speaking so slowly that other people could have noticed, or being so fidgety or restless "
        "that you have been moving around a lot more than usual"]
GAD7 = ["Feeling nervous, anxious, or on edge", "Not being able to stop or control worrying",
        "Worrying too much about different things", "Trouble relaxing",
        "Being so restless that it is hard to sit still", "Becoming easily annoyed or irritable",
        "Feeling afraid, as if something awful might happen"]
ANS = ["Not at all", "Several days", "More than half the days", "Nearly every day"]
q_path = USER / f"questionnaires_{person}.json"
qs = json.loads(q_path.read_text()) if q_path.exists() else {}
FLAG_MODEL = ROOT / "models" / "flags_openmhc.joblib"
SIG = {"RestingHeartRate": ("rhr", "resting heart rate", "bpm"), "HeartRateVariabilitySDNN": ("hrv", "heart rate variability", "ms"),
       "WalkingHeartRateAverage": ("walk_hr", "walking heart rate", "bpm"), "StandTime": ("stand_h", "standing time", "h/day"),
       "RespiratoryRate": ("resp_rate", "breathing rate at rest", "per min")}


def model_prob(key):
    """Calibrated logistic model trained on OpenMHC (scripts/phase12_flags_validate.py models)."""
    if not FLAG_MODEL.exists():
        return None, [], None
    m = joblib.load(FLAG_MODEL).get(key)
    last = d.sort_values("date").tail(90)
    x, z, why = {}, {}, []
    for c in m["cols"]:
        if c == "age":
            x[c] = float(age)
        elif c == "male":
            x[c] = 1.0 if sex == "Male" else 0.0
        else:
            stat, name = c.split("_", 1)
            col = SIG.get(name, (None,))[0]
            v = last[col].dropna() if col in last else pd.Series(dtype=float)
            x[c] = (v.median() if stat == "med" else v.quantile(0.75) - v.quantile(0.25)) if len(v) >= 14 else np.nan
        val = m["median"][c] if pd.isna(x[c]) else x[c]
        z[c] = (val - m["mu"][c]) / m["sd"][c]
    logit_ = m["intercept"] + sum(m["coef"][c] * z[c] for c in m["cols"])
    p = 1 / (1 + np.exp(-logit_))
    contrib = sorted(((m["coef"][c] * z[c], c) for c in m["cols"] if c not in ("age", "male") and pd.notna(x[c])), reverse=True)
    for ctb, c in contrib[:2]:
        if ctb < 0.15:
            break
        stat, name = c.split("_", 1); _, nice, unit = SIG[name]
        word = "higher" if z[c] > 0 else "lower"
        why.append(f"Your typical {nice} is {x[c]:.1f} {unit}, {word} than in most people in the research data "
                   f"(average {m['mu'][c]:.1f})." if stat == "med" else
                   f"Your {nice} varies {'more' if z[c] > 0 else 'less'} from day to day than in most people in the research data.")
    return float(p), why, max(0.35, 1.5 * m["base_rate"])


fl = []
starts = FL.period_starts(d)
if len(starts) >= 4:
    fl += FL.cycle_flags([(b - a).days for a, b in zip(starts[:-1], starts[1:])], FL.period_lengths(d))
fl.append(FL.pmdd_flag(d))
if dose_change is not None and "rhr" in d:
    fl.append(FL.med_change_flag(d.set_index("date")["rhr"], dose_change))
p_sleep, why_sleep, thr_sleep = model_prob("sleep_disorder")
fl.append(FL.sleep_flag(d, p_sleep if (p_sleep is not None and p_sleep >= thr_sleep) else None, why_sleep))
p_bp, why_bp, thr_bp = model_prob("hypertension")
bp = d[["date", "bp_sys", "bp_dia"]].rename(columns={"bp_sys": "sys", "bp_dia": "dia"}) if "bp_sys" in d else None
fl.append(FL.bp_flag(bp, p_bp if (p_bp is not None and p_bp >= thr_bp) else None, why_bp))
fl += FL.mood_prompts(d)
for k in ("PHQ-8", "GAD-7"):
    if k in qs:
        fl.append(FL.questionnaire_flag(k, qs[k]["score"]))
recent = d[d["date"] >= d["date"].max() - pd.Timedelta(days=90)]
fl += FL.device_flags({"irregular_rhythm": int(recent["ev_irregular"].sum()) if "ev_irregular" in recent else 0,
                       "high_hr": int(recent["ev_high_hr"].sum()) if "ev_high_hr" in recent else 0})
fl = FL.sort_flags(fl)

st.subheader("Health check: things worth discussing with a doctor")
st.caption("Suggestions, not diagnoses. Each one says why it appeared and how strong the evidence is. "
           "No flag does not mean you are healthy.")
ICON = {"discuss soon": "🔴", "worth checking": "🟠", "keep an eye on": "🟡"}
if not fl:
    st.success("No flags right now.")
for f in fl:
    with st.container(border=True):
        prob = f" · model estimate {f['probability']:.0%}" if f.get("probability") is not None else ""
        st.markdown(f"{ICON.get(f['level'], '•')} **{f['condition']}** · {f['level']}{prob}")
        for r in f["reasons"]:
            st.markdown(f"- {r}")
        st.caption(f"Evidence: {f['evidence']} · Source: {f['source']}" + (f" · Next step: {f['next_step']}" if f.get("next_step") else ""))
with st.expander("Short questionnaires (PHQ-8 depression, GAD-7 anxiety)"):
    st.caption("Over the last 2 weeks, how often have you been bothered by the following problems? "
               "Standard questionnaires (Pfizer, free to use). If you ever have thoughts of harming yourself, contact your "
               "doctor, call 112 in an emergency, or TelefonSeelsorge 0800 111 0 111 (Germany, free, 24/7).")
    for name, items in [("PHQ-8", PHQ8), ("GAD-7", GAD7)]:
        with st.form(f"q_{name}"):
            st.markdown(f"**{name}**")
            sc = [ANS.index(st.radio(it, ANS, index=0, horizontal=True, key=f"{name}_{i}")) for i, it in enumerate(items)]
            if st.form_submit_button(f"Save {name}"):
                qs[name] = {"score": int(sum(sc)), "date": str(pd.Timestamp.today().date())}
                q_path.write_text(json.dumps(qs)); st.success(f"{name} score: {sum(sc)}")
                st.rerun()

# ------------------------------------------------------------------ ADHD screening (phase 15 / 15b, HYPERAKTIV)
SCREEN_MODEL = ROOT / "models" / "screening_hyperaktiv.joblib"
sc_path = USER / f"screening_{person}.json"
scr = json.loads(sc_path.read_text()) if sc_path.exists() else {"taps": []}
scr.setdefault("taps", [])
ASRS6_PDF = "https://www.hcp.med.harvard.edu/ncs/ftpdir/adhd/6Q_ASRS_English.pdf"


def screen_prob(asrs, wurs, prior):
    """Probability from the HYPERAKTIV model, re-scaled from the study's share with ADHD to the chosen prior."""
    if not SCREEN_MODEL.exists() or asrs is None:
        return None
    M = joblib.load(SCREEN_MODEL)
    m = M["asrs_wurs"] if wurs is not None else M["asrs"]
    x = [asrs] + ([wurs] if wurs is not None else [])
    z = [(v - mu) / sd for v, mu, sd in zip(x, m["mu"], m["sd"])]
    lo = m["intercept"] + sum(c * v for c, v in zip(m["coef"], z))
    p_study = 1 / (1 + np.exp(-lo))
    b = m["base_rate"]
    odds = p_study / (1 - p_study) * (prior / (1 - prior)) / (b / (1 - b))
    why = []
    for col, v in zip(m["cols"], x):
        g = m["groups"][col]; a25, amed, a75 = g["adhd_q25_med_q75"]; c25, cmed, c75 = g["control_q25_med_q75"]
        name = "ASRS (adult symptoms)" if col == "ASRS" else "WURS (childhood symptoms)"
        where = ("in the range typical for people with ADHD in the study" if v >= a25 else
                 "between the two groups" if v > c75 else "in the range typical for people without ADHD in the study")
        why.append(f"{name}: {v:.0f}, {where} (ADHD: middle half {a25:.0f}–{a75:.0f}; other patients: {c25:.0f}–{c75:.0f}).")
    return {"p_study": float(p_study), "p": float(odds / (1 + odds)), "why": why, "model": "asrs_wurs" if wurs is not None else "asrs",
            "auroc": m["eval"]["auroc"], "ci95": m["eval"]["ci95"], "n": m["n"], "base_rate": b}


st.subheader("ADHD screening (experimental)")
st.caption("For people who wonder whether an ADHD assessment is worth it. It cannot diagnose ADHD; only a clinician can. "
           "Tested on 94–96 adults referred to a psychiatric clinic in Norway (HYPERAKTIV): questionnaires separated ADHD from "
           "other diagnoses well; watch data did not help, so it is not used here.")
with st.expander("Step 1 · ASRS 6-question screener (2 minutes)", expanded=False):
    st.markdown(f"Fill in the official form: [ASRS v1.1 screener (PDF)]({ASRS6_PDF}). Count the marks that fall in the "
                "dark shaded boxes. © New York University and Ronald C. Kessler. Kessler et al. 2005, Psychological Medicine.")
    n6 = st.number_input("Marks in the dark shaded boxes (0–6)", 0, 6, int(scr.get("asrs6", 0)), key="asrs6")
    if st.button("Save screener result", key="save6"):
        scr["asrs6"] = int(n6); scr["asrs6_date"] = str(pd.Timestamp.today().date()); sc_path.write_text(json.dumps(scr))
    if "asrs6" in scr:
        if scr["asrs6"] >= 4:
            st.warning(f"{scr['asrs6']} of 6 marks: the official form says 4 or more may be consistent with adult ADHD. "
                       "Worth discussing with a doctor.")
        else:
            st.info(f"{scr['asrs6']} of 6 marks: below the form's cut-off of 4. If you still struggle, talk to a doctor anyway.")
with st.expander("Step 2 · Full questionnaire totals (from your clinician or the official forms)", expanded=False):
    st.caption("ASRS v1.1 18-item total (0–72) and, if available, WURS-25 total (0–100). The app does not show the items: "
               "they are copyrighted and need permission for use outside research.")
    a_in = st.number_input("ASRS 18-item total (0–72), 0 = not done", 0, 72, int(scr.get("asrs18") or 0), key="asrs18")
    w_in = st.number_input("WURS-25 total (0–100), 0 = not done", 0, 100, int(scr.get("wurs") or 0), key="wurs")
    setting = st.radio("Compare me with", ["People referred to a clinic for an ADHD assessment (like the study)",
                                           "A group I specify"], key="setting")
    prior = None
    if setting.startswith("A group"):
        prior = st.slider("Share of people with ADHD in that group (%)", 1, 90, 10, key="prior") / 100
        st.caption("Your choice, not a measured value. Ask your doctor what fits your situation.")
    if st.button("Save totals", key="save18"):
        scr["asrs18"] = int(a_in) or None; scr["wurs"] = int(w_in) or None; sc_path.write_text(json.dumps(scr))
    if scr.get("asrs18"):
        mdl = joblib.load(SCREEN_MODEL) if SCREEN_MODEL.exists() else None
        b = (mdl["asrs_wurs"] if scr.get("wurs") else mdl["asrs"])["base_rate"] if mdl else 0.5
        r = screen_prob(scr["asrs18"], scr.get("wurs"), prior if prior is not None else b)
        if r:
            group = "people referred to a clinic for an ADHD assessment" if prior is None else f"a group where {prior:.0%} have ADHD"
            verb = "had" if prior is None else "would be expected to have"
            st.markdown(f"**Among {group}, about {round(10 * r['p'])} in 10 with answers like yours {verb} ADHD "
                        f"(estimate {r['p']:.0%}).**")
            for w in r["why"]:
                st.markdown(f"- {w}")
            st.caption(f"Model: logistic regression on {r['n']} adults (HYPERAKTIV), tested on people it had not seen: "
                       f"AUROC {r['auroc']:.2f} [{r['ci95'][0]:.2f}–{r['ci95'][1]:.2f}]. The questionnaires may have been "
                       "part of the clinical diagnosis in that study, so real accuracy is probably lower. Not a diagnosis.")
            scr["last_result"] = {"p": r["p"], "group": group, "why": r["why"], "model": r["model"],
                                  "auroc": r["auroc"], "ci95": r["ci95"], "n": r["n"]}
            sc_path.write_text(json.dumps(scr))
st.caption("Step 3 · attention tests: see 'Attention tests' below (tap test and colour-word test).")

# ------------------------------------------------------------------ attention tests (Creyos-style methods, open versions)
st.subheader("Attention tests (optional, under 3 minutes a day)")
st.caption("Open, short versions of two standard attention tasks: the tap test (SART, Robertson et al. 1997) and the "
           "colour-word test (Stroop 1935). There are no population norms, so the app compares each run only with "
           "your own earlier runs. The first 3 runs of each test are practice (people improve just from repeating a "
           "task); a comparison starts after 5 more. Use the same device each time.")
ts_path = USER / f"tests_{person}.json"
tests = json.loads(ts_path.read_text()) if ts_path.exists() else {}
tests.setdefault("taps", list(scr.get("taps", []))); tests.setdefault("stroop", [])
tcol1, tcol2 = st.columns(2)
try:
    import streamlit.components.v1 as components
    with tcol1:
        st.markdown("**Tap test** (about 1.5 minutes)")
        sart = components.declare_component("bw_sart", path=str(ROOT / "app_reference" / "components" / "sart"))
        res = sart(key="sart", default=None)
        if res and res.get("finished_at") not in [t.get("finished_at") for t in tests["taps"]]:
            tests["taps"].append(res); ts_path.write_text(json.dumps(tests))
    with tcol2:
        st.markdown("**Colour-word test** (about 1 minute; not suitable for colour blindness)")
        stroop = components.declare_component("bw_stroop", path=str(ROOT / "app_reference" / "components" / "stroop"))
        res2 = stroop(key="stroop", default=None)
        if res2 and res2.get("finished_at") not in [t.get("finished_at") for t in tests["stroop"]]:
            tests["stroop"].append(res2); ts_path.write_text(json.dumps(tests))
except Exception as e:
    st.caption(f"Tests unavailable here: {e}")
scr["taps"] = tests["taps"]                                  # the doctor PDF lists the tap tests
att = attention_tests({"taps": tests["taps"], "stroop": tests["stroop"]})
if att.get("available") is False:
    st.caption("No tests done yet.")
else:
    for key, nice in [("taps", "Tap test"), ("stroop", "Colour-word test")]:
        a = att.get(key)
        if not a:
            continue
        if not a.get("available"):
            st.caption(f"{nice}: {a['runs']} run(s). Waiting for {a['waiting_for']}.")
        else:
            for m in a["metrics"].values():
                st.markdown(f"- {nice}, {m['name']}: {m['today']:g} (your usual {m['usual']:g}) · **{m['label']}**")
with st.expander("What next?", expanded=False):
    st.markdown("- **Worth an assessment?** If the screener or totals point that way, or daily life is hard regardless, "
                "talk to your GP or a psychiatrist. In Germany adult ADHD is diagnosed by a specialist (psychiatrist).\n"
                "- **Take your report.** The PDF below includes these results, your watch summary and your check-ins.\n"
                "- **After a diagnosis**, guideline care includes information about ADHD, medication and non-drug support "
                "such as CBT-based programmes (NICE NG87). The app does not choose a treatment.")

st.subheader("Report for your clinician")
pdf = build_report(d, name="Demo person (synthetic)" if person == "demo" else "Me", show_risk=show_forecast, flags=fl,
                   screening=scr)
st.download_button("Download one-page PDF", data=pdf, file_name="brain_weather_report.pdf", mime="application/pdf", key="pdf")
st.caption(f"Model: {bundle.get('note', '')}")
