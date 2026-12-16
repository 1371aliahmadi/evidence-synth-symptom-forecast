## 3. The app's questions (Q1-Q13)

The question list is fixed in `bw/questions.py` (9 Dec 2026); `tests/run_all.py` (check 7) fails if a question's data are missing from the newest synthetic version without being listed as a known gap.

| # | Question (user view) | Data | How it is answered | Tested on | Result (section) |
|---|---|---|---|---|---|
| Q1a | Will tomorrow be a hard day? | Check-ins, watch, cycle | Model, risk level | Real (6 datasets) + synthetic | 10.1 |
| Q1b | Any hard day in the next 3 days? | Same | Model | Real + synthetic | 10.1 |
| Q2 | How am I now (today vs my usual; am I getting ill?) | Resting HR, wrist temperature, respiratory rate | Description + illness model | Synthetic only (no real illness labels) | 10.2 |
| Q3 | Does my cycle affect my ADHD? | Period log, check-ins | Personal pattern test + logistic | Synthetic + fem-state | 10.3 |
| Q4 | Premenstrual (PMDD-like) pattern? | Period log, check-ins | Model; doctor report only | Synthetic (+ C-PASS rule on real diaries) | 10.3 |
| Q5 | Is my medication weaker in part of my cycle? | Medication log, period log | Doctor-report topic (no model) | Synthetic check | 10.4 |
| Q6 | What comes with my harder days? | Pain, caffeine, overwhelm, sleep, illness, stress | Per-person comparison | Synthetic check | 10.4 |
| Q7 | What can I do now? | Support suggestions | Suggestions with evidence tags | Literature | 11 |
| Q8 | Which support works for me? | Suggestions, follow-through, ratings | Randomised suggestions; decided at the simulator step | Not yet tested (optional check 6b) | 11 |
| Q9 | Was the forecast right? | "Was today harder than usual?", "doesn't fit" button | Corrections stored with each warning | Design | 12 |
| Q10 | What should my doctor know? | All of the above | Doctor PDF | App test (Streamlit) | 12 |
| Q11 | Share anonymously with research | FHIR export | Consent, de-identification, FHIR | Schema-checked; official HL7 check planned (step 5) | 12 |
| Q12 | ADHD self-check (not medical advice) | ASRS + WURS totals | Logistic, re-scaled to her setting | Real (HYPERAKTIV) | 10.5 |
| Q13 | Are period symptoms coming? (exploratory) | Period log, cramps, sore breasts, energy | Forecast (pilot hypothesis) | fem-state (real), synthetic v1.7 | 10.5 |

**How the list developed** (audit register E; it changed often, which the report states openly):

| When | List |
|---|---|
| 5 Nov, concept | 6 solutions: 1-3 day forecast, overwhelm warning, body-responsive music, fidget sensor, medication wear-off, clinician report |
| 9 Nov, proposal / 22 Nov draft to Charité | Forecast difficult days 1-3 days ahead; adaptive music, haptic breathing, break prompts (bandit); clinician report; FHIR export |
| 23 Nov, data map | 7 data questions (watch features, stress vs workout, baseline time, forecast, cycle, ADHD vs depression, which support works) |
| 30 Nov, report | 13 tested questions |
| 2-4 Dec, synthetic spec / benchmark / pilot | 5, then 4 (hard tomorrow, cycle pattern, ill today, PMDD flag) |
| 8-9 Dec, symptom map | 7 core + 4 bonus, then the current 13 (Q13 added in step 4a) |
