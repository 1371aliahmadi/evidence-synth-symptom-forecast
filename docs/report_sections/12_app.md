## 12. App concept and doctor report (concept, not a finished product)

**Built and tested so far:** a Streamlit reference app (`app_reference/streamlit_app.py`, `report_pdf.py`, tap test and colour-word test components), tested headless with Streamlit AppTest (no errors); iOS development paused (not included here); a FHIR exporter (`bw/fhir_export.py`, schema-checked; official HL7 validation planned in step 5).

**App concept screens:** design canvas "Brain Weather app concept: 12 questions and 10 symptom areas" (9 Dec 2026, design canvas). It shows 12 questions; Q13 (period symptoms) was added afterwards. Each screen names the questions it answers (Q1-Q12) and the symptom areas it covers (A1-A10). Numbers on the screens are demo values (marked [risk level], [illness model], [new item] where no tested value exists yet).

![App concept screens](../../reports/figures/app/fig_app_screens.png)
*Figure 12.1. App concept, 7 screens: 1 Today, 2 Evening check-in, 3 My cycle, 4 Support, 5 Insights, 6 Doctor and research, 7 Sign-up and self-check (CONCEPT, not built; rendered from Ali's export of the design canvas, 10 Dec; single screens in `reports/figures/app/screen_1-7.png`).*

| Part | What the user sees | Basis |
|---|---|---|
| Today vs your usual | Last night's sleep, resting HR, steps vs her last 28 days; cycle day; cycle-adjusted usual (luteal rise +2.5 bpm, -4.6 ms HRV, fem-state) | Sections 5, 7 |
| Daily check-in | Mood, calm, energy, focus, starting tasks, overwhelm (1-5), restless/impulsive, sensory overload; medication; bleeding; "Was today harder than a usual day?" | Sections 3, 8 |
| Forecast (Q1) | Risk level for tomorrow / next 3 days; experimental, gated to her own riskiest days; "This doesn't fit how I feel" button | Section 10.1 |
| Body signals (Q2) | "Body signals above your usual" (illness model experimental) | Section 10.2 |
| Cycle (Q3, Q4, Q13) | Personal pattern only when the statistical test finds one; PMDD hint in the doctor report only | Section 10.3 |
| Support (Q7, Q8) | Randomised suggestions (50% none), rating 2-4 h later; list from section 11 | Section 11 |
| Doctor report (Q10) | PDF: check-ins over time, medication, data completeness, check-ins by cycle day, health flags (C-PASS, FIGO cycles, heart rate after dose change, sleep, blood pressure, PHQ-8 / GAD-7), screening totals, tap tests, watch context | Archive A6, A13, A17 |
| Research sharing (Q11) | Consent, de-identification, FHIR export | Step 5 |

![Doctor report preview](../../reports/figures/pdf_preview_v14-1.png)
*Figure 12.2. Doctor PDF, first page (app v1.4 preview, synthetic person).*

Regulation: no diagnostic claims (software informing diagnosis would be at least class IIa under EU MDR Rule 11); GDPR special-category data; ethics route via Charité or BHT for a pilot. Licences: ASRS v1.1 6-question screener free if unaltered with copyright notice; ASRS-18 needs a licence (NYU); WURS licence not found, so the app asks only for totals; TabPFN v3 is research-only.
