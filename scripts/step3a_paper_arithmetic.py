"""Step 3a: every calculation we did on published numbers to get a v1.6 setting (no data files; inputs are copied from the papers).
Each block names the paper and table. Output: reports/results/step3a_paper_arithmetic.json
Run: python scripts/step3a_paper_arithmetic.py
"""
import json, math, statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "results" / "step3a_paper_arithmetic.json"
R = {}

# 1. Restless/impulsive ADHD shift: Adler et al. 2019, Int J Clin Pract 73:e13260, Table 3 (PMC6585602)
#    item means (SD), ADHD n=465 vs no ADHD n=21,932; d = (mean ADHD - mean no ADHD) / SD no ADHD
adler = {"fidget or squirm": (3.14, 1.97, 1.13), "feel restless or fidgety": (2.94, 1.84, 0.95),
         "feel overly active/compelled": (2.55, 1.67, 0.93), "leave your seat": (2.15, 1.38, 0.73),
         "talking too much": (2.66, 1.75, 0.94), "finishing sentences": (2.62, 1.78, 0.94),
         "difficulty waiting turn": (2.43, 1.61, 0.86), "interrupt others": (2.51, 1.76, 0.82)}
d = {k: round((a - b) / s, 2) for k, (a, b, s) in adler.items()}
R["restless_adhd_d_by_item"] = d
R["restless_adhd_d_median"] = st.median(d.values())

# 2. Combined vs inattentive gap: Corominas-Roso et al. 2015, Int J Neuropsychopharmacol 18(9):pyv027, Table 2 (PMC4576517)
#    CAARS hyperactivity 22.27 (6.39) combined vs 12.58 (6.25) inattentive; pooled SD (equal weights)
gap = (22.27 - 12.58) / math.sqrt((6.39 ** 2 + 6.25 ** 2) / 2)
R["restless_combined_minus_inattentive_sd"] = round(gap, 2)
# 3. Split so the ADHD average equals the median d, with v1.5's inattentive share 0.45 (HYPERAKTIV, phase 21)
share_in = 0.45
comb = R["restless_adhd_d_median"] + share_in * gap
R["restless_shift"] = {"combined": round(comb, 2), "inattentive": round(comb - gap, 2),
                       "check_average": round((1 - share_in) * comb + share_in * (comb - gap), 2)}
# 4. Range of the ADHD scale so the average runs 0.8-1.25 SD (1.25 = HYPERAKTIV ASRS total SMD, step3a_hyperaktiv_asrs.json)
R["restless_adhd_scale_range"] = [round(0.8 / R["restless_adhd_d_median"], 2), round(1.25 / R["restless_adhd_d_median"], 2)]

# 5. Sleep latency ADHD: Diaz-Roman 2018 SMD 0.80 x SD 26 min (Robbins et al. 2024, Apple Watch, Table 4)
R["latency_adhd_extra_min"] = round(0.80 * 26, 1)
R["latency_gamma"] = {"shape": round((17 / 26) ** 2, 3), "scale_min": round(26 ** 2 / 17, 1)}
# 6. Wake-ups: mean 1.9, SD 2.3 (Saeb et al. 2024, Verily watch, Table 3) -> negative binomial
p_ = 1.9 / 2.3 ** 2
R["wakeups_negbin"] = {"p": round(p_, 3), "n": round(1.9 * p_ / (1 - p_), 3)}
# 7. Noise: between-person SD 6 dB and ICC (Jorgensen 2025) -> within-person SD
R["noise_within_sd_db"] = {str(icc): round(6 * math.sqrt((1 - icc) / icc), 1) for icc in (0.25, 0.375, 0.5)}
# 8. Reminder delay: Sankesara et al. 2025, Table 3 (hours): mean 19.14 vs 11.69; SD across notifications 15.88 vs 8.97
R["reminder_adhd_mult_mean"] = round(19.14 / 11.69, 2)
R["reminder_adhd_mult_spread"] = round(15.88 / 8.97, 2)
R["reminder_lognormal_sigma"] = {g: round(math.sqrt(math.log(1 + (sd / m) ** 2)), 2) for g, m, sd in
                                 [("no_adhd", 11.69, 8.97), ("adhd", 19.14, 15.88)]}
# 9. Noise -> annoyance upper bound: Zhang et al. 2020, OR 1.20 per unit dB(A) (unit not stated), logistic latent SD pi/sqrt(3)
R["noise_annoyance_latent_sd_per_db"] = round(math.log(1.20) / (math.pi / math.sqrt(3)), 3)

# 10. Men's comorbidity with ADHD: women's value 0.50 (Broughton et al. 2025) x men/women ratio within ADHD
#     (Solberg et al. 2018 Acta Psychiatr Scand 137(3):176, Table 3, registry: MDD 20.3% men vs 28.8% women; anxiety 18.2% vs 26.3%)
R["men_adhd_ratio"] = {"depression": round(20.3 / 28.8, 2), "anxiety": round(18.2 / 26.3, 2)}
R["men_adhd_share"] = {k: round(0.50 * r, 2) for k, r in R["men_adhd_ratio"].items()}

OUT.write_text(json.dumps(R, indent=1))
print(json.dumps(R, indent=1))
