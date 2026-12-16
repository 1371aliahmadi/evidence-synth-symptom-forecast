"""FHIR R4 export of SYNTHETIC Brain Weather data and model answers.

What it writes (one transaction Bundle per woman, loadable into any FHIR R4 server with POST to the server base):
  Patient                    the woman (birth year only, female), tagged as synthetic test data
  Condition                  ADHD, self-reported at sign-up (only if she has it)
  Observation (survey)       sign-up questionnaire totals: ASRS-18, WURS; contraception
  MedicationStatement        ADHD medication class (stimulant / non-stimulant), if any
  Observation (daily)        Apple Watch-style day values: resting HR, HRV (SDNN), steps, sleep, ... (LOINC where a
                             standard code exists, otherwise the project code system below)
  Observation (daily)        period log (bleeding), medication taken today, 90-second attention task (SART)
  Questionnaire              the daily check-in form (once per bundle)
  QuestionnaireResponse      each daily check-in she filled in
  RiskAssessment             model answers: Q1 hard day tomorrow, Q3 ill today (per forecast day), Q4 PMDD hint
  Observation                Q2 personal cycle pattern (window or none)

Never exported: the simulator's hidden truth (pmdd, cyclical_responder, depression, anxiety, hidden state, illness).
Only what the app itself would know (sign-up answers, watch, check-ins, logs) and what the models output.

Usage:
  python -m bw.fhir_export --src data/synthetic/v1_5 --answers reports/answers/v1_5 --out reports/fhir \
         [--women W1710,W1904,W1705 | --all-bench] [--ndjson]
  Everyone in a version (10 Dec 2026; women and men, v1.6/v1.7 items included, streamed to gzipped NDJSON,
  plus random sample bundles for the official HL7 validator):
  python -m bw.fhir_export --src data/synthetic/v1_7_fixed --answers none --out reports/fhir_v1_7 --all
"""
import argparse, json, math
from datetime import date, timedelta
from pathlib import Path
import pandas as pd

BASE = "https://brainweather.example/fhir"
CS = f"{BASE}/CodeSystem/brain-weather"            # project codes where no standard code fits
LOINC, UCUM, SNOMED = "http://loinc.org", "http://unitsofmeasure.org", "http://snomed.info/sct"
OBS_CAT = "http://terminology.hl7.org/CodeSystem/observation-category"
SYNTH_TAG = {"system": "http://terminology.hl7.org/CodeSystem/v3-ActReason", "code": "HTEST",
             "display": "test health data"}
NOTE = "SYNTHETIC data from the Brain Weather simulator v1.5 (hackathon prototype). Not a real person. Not for clinical use."

# daily watch signals: column -> (codings, display, unit, ucum, category)
WATCH = {
    "rhr": ([(LOINC, "40443-4", "Heart rate --resting")], "Resting heart rate", "beats/minute", "/min", "vital-signs"),
    "hrv_sdnn": ([(LOINC, "80404-7", "R-R interval.standard deviation (Heart rate variability)")],
                 "Heart rate variability (SDNN)", "ms", "ms", "vital-signs"),
    "steps": ([(LOINC, "41950-7", "Number of steps in 24 hour Measured")], "Steps", "steps", "{steps}", "activity"),
    "sleep_min": ([(LOINC, "93832-4", "Sleep duration")], "Sleep duration", "min", "min", "activity"),
    "sleep_onset_h": ([(CS, "sleep-onset", "Sleep onset, hours after midnight")], "Sleep onset", "h", "h", "activity"),
    "sleep_eff": ([(CS, "sleep-efficiency", "Sleep efficiency")], "Sleep efficiency", "%", "%", "activity"),
    "active_min": ([(CS, "active-minutes", "Active minutes per day")], "Active minutes", "min", "min", "activity"),
    "sedentary_min": ([(CS, "sedentary-minutes", "Sedentary minutes per day")], "Sedentary minutes", "min", "min", "activity"),
    "wrist_temp_delta": ([(CS, "wrist-temp-delta", "Sleeping wrist temperature, change from her baseline")],
                         "Wrist temperature change", "Cel", "Cel", "vital-signs"),
    "wear_hours": ([(CS, "watch-wear-hours", "Hours the watch was worn")], "Watch wear time", "h", "h", "activity"),
    # v1.6 / v1.7 signals (skipped automatically when the column is not in the data)
    "resp_rate": ([(LOINC, "9279-1", "Respiratory rate")], "Respiratory rate", "breaths/minute", "/min", "vital-signs"),
    "walking_hr": ([(CS, "walking-heart-rate", "Walking heart rate average")], "Walking heart rate", "beats/minute", "/min", "vital-signs"),
    "sleep_latency_min": ([(CS, "sleep-latency", "Time to fall asleep")], "Time to fall asleep", "min", "min", "activity"),
    "wakeups": ([(CS, "sleep-wakeups", "Wake-ups per night")], "Wake-ups", "count", "{count}", "activity"),
    "stand_time": ([(CS, "stand-time", "Stand time (OpenMHC daily units)")], "Stand time", "h", "h", "activity"),
    "noise_dba": ([(CS, "noise-exposure", "Environmental noise exposure, daily average")], "Noise exposure", "dB(A)", "dB[A]", "activity"),
    "reminder_response_min": ([(CS, "reminder-response", "Minutes from reminder to opening the check-in")], "Reminder response time", "min", "min", "survey"),
}
CHECKIN = [  # linkId, text, type, low, high
    ("mood", "Mood today (1 low - 5 good)", "integer", 1, 5),
    ("calm", "Calm today (1 tense - 5 calm)", "integer", 1, 5),
    ("energy", "Energy today (1 low - 5 high)", "integer", 1, 5),
    ("focus", "Focus today (1 scattered - 5 focused)", "integer", 1, 5),
    ("task_start", "Starting tasks today (1 very hard - 5 easy)", "integer", 1, 5),
    ("overwhelm", "Overwhelm today (1 none - 5 very)", "integer", 1, 5),
    ("restless_impulsive", "Restless or impulsive today (1 not at all - 5 very)", "integer", 1, 5),
    ("sensory_overload", "Noise, crowds, light or touch overwhelmed me today (1 not at all - 5 very)", "integer", 1, 5),
    ("pain", "Pain or cramps today (0 none - 2 strong)", "integer", 0, 2),
    ("breast_tenderness", "Sore breasts today (0 none - 2 strong)", "integer", 0, 2),
    ("caffeine", "Caffeine today (0 none - 2 a lot)", "integer", 0, 2),
    ("hard_self", "Was today a hard day?", "boolean", None, None),
]
WIN_TEXT = {"week_before": "the week before her period", "period_1_3": "the first 3 days of her period",
            "ovulatory": "around ovulation", "none": "no cycle pattern found"}


def cc(codings, text=None):
    c = {"coding": [{"system": s, "code": k, "display": d} for s, k, d in codings]}
    if text: c["text"] = text
    return c


def meta():
    return {"tag": [SYNTH_TAG]}


def ref(rtype, rid):
    return {"reference": f"{rtype}/{rid}"}


def ok(v):
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def obs(rid, pid, codings, text, cat, when, **value):
    r = {"resourceType": "Observation", "id": rid, "meta": meta(), "status": "final",
         "category": [cc([(OBS_CAT, cat, cat)])], "code": cc(codings, text), "subject": ref("Patient", pid),
         "effectiveDateTime": str(when)}
    r.update(value)
    return r


def questionnaire():
    items = []
    for lid, text, typ, lo, hi in CHECKIN:
        it = {"linkId": lid, "text": text, "type": typ, "required": False}
        items.append(it)
    return {"resourceType": "Questionnaire", "id": "bw-daily-checkin", "meta": meta(),
            "url": f"{BASE}/Questionnaire/bw-daily-checkin", "version": "1.5", "name": "BrainWeatherDailyCheckin",
            "title": "Brain Weather evening check-in", "status": "draft", "subjectType": ["Patient"], "item": items}


def woman_resources(p, d, ans):
    pid = f"bw-{p.person_id}"
    first = d.date.min()
    out = [{"resourceType": "Patient", "id": pid, "meta": meta(), "active": True,
            "gender": "male" if str(getattr(p, "sex", "female")) == "male" else "female",
            "birthDate": str(first.year - int(p.age)),
            "identifier": [{"system": f"{BASE}/synthetic-id", "value": p.person_id}],
            "extension": [{"url": f"{BASE}/StructureDefinition/note", "valueString": NOTE}]}]
    if int(p.adhd) == 1:
        out.append({"resourceType": "Condition", "id": f"{pid}-adhd", "meta": meta(),
                    "clinicalStatus": cc([("http://terminology.hl7.org/CodeSystem/condition-clinical", "active", "Active")]),
                    "category": [cc([("http://terminology.hl7.org/CodeSystem/condition-category", "problem-list-item",
                                      "Problem List Item")])],
                    "code": cc([(SNOMED, "406506008", "Attention deficit hyperactivity disorder")], "ADHD"),
                    "subject": ref("Patient", pid), "recordedDate": str(first),
                    "note": [{"text": "Self-reported diagnosis at app sign-up (synthetic)."}]})
    for col, code, text in [("asrs18_total", "asrs18-total", "ASRS-18 total score (adult ADHD self-report)"),
                            ("wurs_total", "wurs-total", "WURS total score (childhood ADHD symptoms, retrospective)")]:
        out.append(obs(f"{pid}-{code}", pid, [(CS, code, text)], text, "survey", first,
                       valueQuantity={"value": int(getattr(p, col)), "unit": "score", "system": UCUM, "code": "{score}"}))
    out.append(obs(f"{pid}-contraception", pid, [(CS, "contraception", "Contraception method")], "Contraception",
                   "social-history", first, valueCodeableConcept=cc([(CS, f"contraception-{p.contraception}",
                                                                      p.contraception.replace("_", " "))])))
    if p.medication != "none":
        out.append({"resourceType": "MedicationStatement", "id": f"{pid}-adhd-med", "meta": meta(), "status": "active",
                    "medicationCodeableConcept": {"text": f"ADHD medication, {p.medication} (class only, synthetic)"},
                    "subject": ref("Patient", pid), "effectivePeriod": {"start": str(first)},
                    "dateAsserted": str(first), "reasonReference": [ref("Condition", f"{pid}-adhd")]})

    for r in d.itertuples(index=False):
        day = f"d{int(r.day):03d}"
        for col, (codings, text, unit, ucum, cat) in WATCH.items():
            v = getattr(r, col, None)
            if ok(v):
                out.append(obs(f"{pid}-{col.replace('_', '-')}-{day}", pid, codings, text, cat, r.date,
                               valueQuantity={"value": round(float(v), 2), "unit": unit, "system": UCUM, "code": ucum}))
        if isinstance(r.bleeding, str):
            out.append(obs(f"{pid}-bleeding-{day}", pid, [(CS, "menstrual-bleeding", "Menstrual bleeding today")],
                           "Period log", "survey", r.date,
                           valueCodeableConcept=cc([(CS, f"bleeding-{r.bleeding}", r.bleeding)])))
        if isinstance(r.medication_taken, str) and r.medication_taken != "not on medication":
            out.append(obs(f"{pid}-med-taken-{day}", pid, [(CS, "adhd-med-taken", "ADHD medication taken today")],
                           "Medication taken today", "survey", r.date,
                           valueCodeableConcept=cc([(CS, f"med-{r.medication_taken}", r.medication_taken)])))
        if ok(r.sart_rt_sd_ms):
            comps = [{"code": cc([(CS, k, t)]), "valueQuantity": {"value": round(float(getattr(r, c)), 3), "unit": u,
                                                                   "system": UCUM, "code": uc}}
                     for c, k, t, u, uc in [("sart_omission_share", "sart-omission", "Missed targets share", "1", "1"),
                                            ("sart_commission_share", "sart-commission", "Wrong presses share", "1", "1"),
                                            ("sart_rt_sd_ms", "sart-rt-sd", "Reaction time spread (SD)", "ms", "ms")]
                     if ok(getattr(r, c))]
            out.append(obs(f"{pid}-sart-{day}", pid, [(CS, "sart-90s", "90-second attention task (SART)")],
                           "Attention task", "exam", r.date, component=comps))
        sug = getattr(r, "support_suggested", None)
        if isinstance(sug, str):
            done = getattr(r, "support_done", None)
            extra = {"component": [{"code": cc([(CS, "support-done", "She did the suggested action")]),
                                    "valueBoolean": bool(done == 1)}]} if ok(done) else {}
            out.append(obs(f"{pid}-support-{day}", pid, [(CS, "support-suggestion", "Support action suggested by the app")],
                           "Support suggestion", "survey", r.date,
                           valueCodeableConcept=cc([(CS, f"support-{sug}", sug.replace("_", " "))]), **extra))
        if int(r.checked_in) == 1:
            items = []
            for lid, text, typ, lo, hi in CHECKIN:
                v = getattr(r, lid, None)
                if ok(v):
                    ans_ = {"valueBoolean": bool(v)} if typ == "boolean" else {"valueInteger": int(round(v))}
                    items.append({"linkId": lid, "text": text, "answer": [ans_]})
            out.append({"resourceType": "QuestionnaireResponse", "id": f"{pid}-checkin-{day}", "meta": meta(),
                        "questionnaire": f"{BASE}/Questionnaire/bw-daily-checkin|1.5", "status": "completed",
                        "subject": ref("Patient", pid), "authored": str(r.date), "item": items})

    date_of = dict(zip(d.day, d.date))
    model_note = "Model output from the Brain Weather research prototype (synthetic data). Not a diagnosis."
    for q, col, text, shift in [("q1", "p_hard_tomorrow", "Hard day tomorrow (her own rating)", 1),
                                ("q3", "p_ill_today", "Ill today (infection-like change in watch signals)", 0)]:
        a = ans.get(q)
        if a is None: continue
        for r in a[a.person_id == p.person_id].itertuples(index=False):
            when = date_of[int(r.day)]
            target = when + timedelta(days=shift)
            out.append({"resourceType": "RiskAssessment", "id": f"{pid}-{q}-d{int(r.day):03d}", "meta": meta(),
                        "status": "final", "subject": ref("Patient", pid), "occurrenceDateTime": str(when),
                        "method": {"text": str(r.reason)},
                        "code": cc([(CS, f"bw-{q}", text)], text),
                        "prediction": [{"outcome": {"text": text}, "probabilityDecimal": round(float(getattr(r, col)), 4),
                                        "whenPeriod": {"start": str(target), "end": str(target)}}],
                        "note": [{"text": model_note}]})
    last = d.date.max()
    a = ans.get("q4")
    if a is not None and (a.person_id == p.person_id).any():
        r = a[a.person_id == p.person_id].iloc[0]
        out.append({"resourceType": "RiskAssessment", "id": f"{pid}-q4", "meta": meta(), "status": "final",
                    "subject": ref("Patient", pid), "occurrenceDateTime": str(last), "method": {"text": str(r.reason)},
                    "code": cc([(CS, "bw-q4", "PMDD hint")], "PMDD hint"),
                    "prediction": [{"outcome": {"text": "Pattern worth discussing with a doctor: possible PMDD "
                                                        "(screening hint, not a diagnosis)"},
                                    "probabilityDecimal": round(float(r.p_pmdd), 4)}],
                    "note": [{"text": model_note}]})
    a = ans.get("q2")
    if a is not None and (a.person_id == p.person_id).any():
        r = a[a.person_id == p.person_id].iloc[0]
        w = r.window if int(r.has_cycle_pattern) == 1 else "none"
        out.append(obs(f"{pid}-q2", pid, [(CS, "bw-q2", "Personal cycle pattern")], "Personal cycle pattern",
                       "survey", last, valueCodeableConcept=cc([(CS, f"window-{w}", WIN_TEXT.get(w, w))]),
                       note=[{"text": model_note}]))
    return out


def bundle(resources):
    return {"resourceType": "Bundle", "type": "transaction", "meta": meta(),
            "entry": [{"fullUrl": f"{BASE}/{r['resourceType']}/{r['id']}", "resource": r,
                       "request": {"method": "PUT", "url": f"{r['resourceType']}/{r['id']}"}} for r in resources]}


def validate(b):
    """Structural check with the fhir.resources (pydantic) R4B models, plus: every reference resolves in the bundle."""
    from fhir.resources.R4B.bundle import Bundle
    Bundle.model_validate(b) if hasattr(Bundle, "model_validate") else Bundle.parse_obj(b)
    ids = {f"{e['resource']['resourceType']}/{e['resource']['id']}" for e in b["entry"]}
    bad = []
    def walk(x):
        if isinstance(x, dict):
            if set(x) == {"reference"} and x["reference"] not in ids: bad.append(x["reference"])
            for v in x.values(): walk(v)
        elif isinstance(x, list):
            for v in x: walk(v)
    walk(b)
    assert not bad, f"unresolved references: {sorted(set(bad))[:5]}"


def main():
    global NOTE
    import gzip, random
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/synthetic/v1_5"); ap.add_argument("--answers", default="reports/answers/v1_5")
    ap.add_argument("--out", default="reports/fhir"); ap.add_argument("--women", default="W1710,W1904,W1705")
    ap.add_argument("--all-bench", action="store_true"); ap.add_argument("--ndjson", action="store_true")
    ap.add_argument("--all", action="store_true", help="every person (women and men); writes gzipped NDJSON per resource type, streamed")
    ap.add_argument("--sample-bundles", type=int, default=30, help="with --all: also write this many random people as bundles (for the HL7 validator)")
    ap.add_argument("--validate-every", type=int, default=50, help="with --all: structural check on every Nth person")
    ap.add_argument("--no-validate", action="store_true")
    a = ap.parse_args()
    ver = Path(a.src).name
    NOTE = NOTE.replace("simulator v1.5", f"simulator {ver}")
    P = pd.read_parquet(Path(a.src) / "persons.parquet"); D = pd.read_parquet(Path(a.src) / "daily.parquet")
    if a.all:
        people = list(P.person_id)
    else:
        people = [f"W{i:04d}" for i in range(1701, 2001)] if a.all_bench else a.women.split(",")
    ans = {}
    for q, f in [("q1", "q1_hard_tomorrow.csv"), ("q2", "q2_cycle_pattern.csv"), ("q3", "q3_ill_today.csv"),
                 ("q4", "q4_pmdd_flag.csv")]:
        if (Path(a.answers) / f).exists(): ans[q] = pd.read_csv(Path(a.answers) / f)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    qn = questionnaire(); counts = {"Questionnaire": 1}; nd = {}
    sample = set(random.Random(7).sample(people, min(a.sample_bundles, len(people)))) if a.all else set(people)
    if a.all:
        (out / "sample_bundles").mkdir(exist_ok=True)
        gz = {}
        def write_nd(r):
            t = r["resourceType"]
            if t not in gz:
                gz[t] = gzip.open(out / f"{t}.ndjson.gz", "wt", encoding="utf-8")
            gz[t].write(json.dumps(r) + "\n")
        write_nd(qn)
    Dg = dict(tuple(D.groupby("person_id", sort=False)))
    for k, w in enumerate(people):
        p = P[P.person_id == w].iloc[0]; d = Dg[w].sort_values("day")
        res = woman_resources(p, d, ans)
        if w in sample or not a.all:
            b = bundle([qn] + res)
            if not a.no_validate: validate(b)
            (out / ("sample_bundles" if a.all else ".") / f"bundle_{w}.json").write_text(json.dumps(b, indent=1))
        elif not a.no_validate and k % a.validate_every == 0:
            validate(bundle([qn] + res))
        for r in res:
            counts[r["resourceType"]] = counts.get(r["resourceType"], 0) + 1
            if a.all:
                write_nd(r)
            elif a.ndjson:
                nd.setdefault(r["resourceType"], []).append(json.dumps(r))
        if a.all and (k + 1) % 100 == 0:
            print(f"{k+1}/{len(people)} people, {sum(counts.values()):,} resources", flush=True)
    if a.all:
        for f in gz.values(): f.close()
    if nd:
        nd["Questionnaire"] = [json.dumps(qn)]
    for t, lines in nd.items():
        (out / f"{t}.ndjson").write_text("\n".join(lines) + "\n")
    summary = {"note": NOTE, "people": len(people), "first_people": people[:5], "resources": counts, "fhir_version": "4.0.1",
               "sample_bundles_for_hl7_validator": sorted(sample) if a.all else None,
               "never_exported": ["pmdd", "cyclical_responder", "responder_window", "depression", "anxiety",
                                  "hidden state", "illness truth", "true support effects"]}
    (out / "summary.json").write_text(json.dumps(summary, indent=1)); print(json.dumps({k: v for k, v in summary.items() if k != "sample_bundles_for_hl7_validator"}, indent=1))


if __name__ == "__main__":
    main()
