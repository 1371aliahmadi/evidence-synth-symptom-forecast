# SYNTHETIC sample: not real people

20 generated people (16 women, 4 men) × 180 days from synthetic data v1.7 (fixed settings, seed 20261209).
The full set (3,000 people, 540,000 rows) is regenerated with `python scripts/step3g_generate_v1_7.py`.

| File | Rows | Content |
|---|---|---|
| `persons.csv` | 20 | one row per person: age, ADHD, PMDD, medication, cycle settings |
| `daily.csv` | 3,600 | one row per person and day: watch signals and 1–5 check-in answers (what a model sees) |
| `truth.csv` | 3,600 | the hidden truth built in: hidden state, hard day, cycle phase, illness (for testing only) |
| `FROZEN.json` | – | fingerprint of the frozen full version |
