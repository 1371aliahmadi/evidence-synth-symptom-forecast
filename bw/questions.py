"""The app's questions (symptom map doc, 9 Dec 2026) and the data each one needs in the synthetic data.
tests/run_all.py checks this list against the newest frozen synthetic version: a question whose data is missing must be listed
under OPEN (with the planned fix); any other missing column fails the test. This is how a new question or symptom cannot be
forgotten again. Keep this list and docs/OPEN_ITEMS.md in step; change both when the question list changes.
Columns: daily.parquet, persons.parquet and truth.parquet of data/synthetic/<version>/.
"""
QUESTIONS = {
    "Q1 hard day tomorrow / next 3 days": ["mood", "calm", "energy", "focus", "task_start", "overwhelm", "rhr", "sleep_min", "bleeding", "hard_rated"],
    "Q2 how am I now (today vs usual, illness check)": ["rhr", "wrist_temp_delta", "resp_rate", "illness"],
    "Q3 does my cycle affect my ADHD": ["bleeding", "wrist_temp_delta", "cyclical_responder", "responder_window"],
    "Q4 premenstrual (PMDD-like) pattern": ["bleeding", "pmdd"],
    "Q5 medication weaker in part of my cycle": ["medication_taken", "bleeding", "dr__medication__cycle_loss_in_window"],
    "Q6 what comes with my harder days": ["pain", "caffeine", "overwhelm", "sleep_min", "illness", "stress_period"],
    "Q7 what can I do now (support suggestions)": ["support_suggested", "support_done"],
    "Q8 which support works for me": ["support_suggested", "support_done", "support_state_effect"],
    "Q9 was the forecast right (corrections)": ["hard_self"],
    "Q10 what should my doctor know": [],
    "Q11 share anonymously with research (FHIR)": [],
    "Q12 ADHD self-check (not medical advice)": ["adhd", "asrs18_total", "wurs_total", "sart_omission_share", "sart_rt_sd_ms"],
    "Q13 are period symptoms coming (exploratory)": ["bleeding", "pain", "breast_tenderness", "energy"],   # pain = the cramps item
}
# Known gaps: column -> planned fix. Listed here AND in docs/OPEN_ITEMS.md.
OPEN = {
    "dr__medication__cycle_loss_in_window": "v1.7 (medication x cycle switched on); v1.6 has none on purpose (3 Dec)",
    "support_suggested": "v1.7 support layer (docs/STEP6_SUPPORT_EVIDENCE.md)",
    "support_done": "v1.7 support layer",
    "support_state_effect": "v1.7 support layer (truth)",
    "breast_tenderness": "v1.7: sore breasts from fem-state (scripts/step3e); cramps already exist as 'pain' since v1.5",
}
NEWEST = ["v1_7_fixed", "v1_6_fixed"]   # the check uses the first one that exists on this computer
