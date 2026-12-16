## 1. Summary

**What we built.** An app concept (Apple Watch + a short evening check-in + period and medication log) that answers 13 questions for women with ADHD, a doctor report, and the evidence behind each part: tests on 6 real public datasets plus HYPERAKTIV, and a synthetic data generator (v1.7: 2,000 women + 1,000 men x 180 days) built from 143 sourced settings to test the questions no public dataset can answer.

**Main results**

| Question | Best model | Result | Meaning |
|---|---|---|---|
| Q1a hard day tomorrow (real, 6 datasets) | TabPFN v3 | +0.027 AUROC over "tomorrow like today" (nested +0.025); better on 4 of 6 datasets | A small, consistent gain; the forecast comes from her own check-ins |
| Q1b hard day in the next 3 days (real) | Stack of 4 models | +0.020 (nested +0.013); 1 of 6 datasets | Weaker; a simple logistic model is as good within noise |
| Watch alone (real) | - | Near chance for how a day feels | The watch tracks rhythms (sleep, activity, heart, cycle), not feelings |
| Q2 illness signals (SYNTHETIC) | GRU, 28 days | AUROC 0.803 vs 0.588 for a resting-HR rule | Promising, but no real illness labels |
| Q3 cycle pattern (SYNTHETIC) | Logistic | 43% of built-in patterns found, 1.9% false | Show a pattern only when the test finds one |
| Q4 PMDD hint (SYNTHETIC) | Stack | AUROC 0.909 | Doctor report only |
| Q5 medication x cycle, Q6 context links (SYNTHETIC checks) | - | Not detectable per person within 6 months | Doctor-report topics, "possible, not proven" |
| Trend cards (SYNTHETIC check) | - | Clear check-in changes found in about 40% within 2 weeks, <= 2.6% false alarms | Trend cards work for clear changes |
| Q12 ADHD self-check (real, HYPERAKTIV) | Logistic, ASRS + WURS | AUROC 0.819 (76 adults) | Questionnaires work; wrist data did not help |
| Synthetic -> real transfer | - | Synthetic-trained models lose to the rule on real data | Synthetic data test methods; real data train the forecast |

**Support (Q7, Q8).** 17 suggestions are listed with their papers, plus 8 untested timing ideas (section 11). Short actions (slow breathing, music, short exercise, white/pink noise for focus) help for minutes, not for the whole day; heat and regular exercise have good evidence for period pain and PMS; several popular ideas (quiet break, body doubling, medication reminders) have little or no evidence.

**Main limits.** No real dataset combines ADHD, the cycle, a watch and daily ratings; real gains are small; per-person effects (cycle-linked medication loss, context links, which support works) need longer data. Next: export with golden tests and FHIR (step 5), simulator, presentation, and a pilot study in women with ADHD.
