"""Phase 8: does cycle awareness cut false alarms? (simulation; the ADHD x cycle link has no dataset)

Simulated women, 180 days each. Cycle lengths drawn from the Creighton data (Phase 5): each woman gets a
personal mean length (resampled from observed lengths) and day-to-day cycle variation (SD 2.2 days, the
median within-woman SD found in Phase 5). Luteal phase = the last 14 days of each cycle (textbook assumption).
Physiology: resting HR rises in the luteal phase by `shift` within-person SDs (direction: Alzueta et al. 2022;
size unknown -> swept 0 to 1 SD). Symptoms: daily hard-day risk 15%, multiplied by `risk_ratio` on the
3 premenstrual + first 3 menstrual days (direction: worst around menstruation, Zaritsky/Reed/Evans pilot;
Osianlis et al. 2025; size unknown -> swept).
Detector: alarm when tomorrow's predicted risk is high, using a stress-like physiology signal (z of resting HR).
  cycle-blind : z against a rolling 28-day baseline
  cycle-aware : z against the woman's own phase-specific baseline (follicular vs luteal)
Reported: false alarms per week (alarm on a day that was not hard) and precision. All numbers are simulated.
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bw.config import RES, FIG, RANDOM_SEED
from bw.loaders import load_cycles

rng = np.random.default_rng(RANDOM_SEED)
L = pd.to_numeric(load_cycles()["cycle_length"], errors="coerce").dropna()
L = L[(L >= 21) & (L <= 45)].values
DAYS, N, BASE_RISK, SIGNAL = 180, 300, 0.15, 0.5   # SIGNAL: true hard days raise the physiology z by 0.5 SD


def simulate(shift, risk_ratio):
    fa_blind = fa_aware = al_blind = al_aware = tp_blind = tp_aware = 0
    ph_fa = {"b": {"luteal": 0, "follicular": 0}, "a": {"luteal": 0, "follicular": 0}}; ph_days = {"luteal": 0, "follicular": 0}
    for _ in range(N):
        mean_len = rng.choice(L)
        phase = np.empty(DAYS, dtype=object); near_mens = np.zeros(DAYS, bool); t = 0
        while t < DAYS:
            cl = int(np.clip(round(rng.normal(mean_len, 2.2)), 21, 45))
            for k in range(cl):
                if t + k < DAYS:
                    phase[t + k] = "luteal" if k >= cl - 14 else "follicular"
                    near_mens[t + k] = (k < 3) or (k >= cl - 3)
            t += cl
        p = np.where(near_mens, np.minimum(BASE_RISK * risk_ratio, 0.95), BASE_RISK)
        hard = rng.random(DAYS) < p
        # physiology observed the evening before each day
        x = rng.normal(0, 1, DAYS) + shift * (phase == "luteal") + SIGNAL * hard
        s = pd.Series(x)
        blind = (s - s.shift(1).rolling(28, min_periods=7).mean()) / s.shift(1).rolling(28, min_periods=7).std()
        aware = blind.copy()
        for ph in ["follicular", "luteal"]:
            m = pd.Series(np.where(phase == ph, x, np.nan))
            mu = m.shift(1).rolling(56, min_periods=7).mean().ffill(); sd = m.shift(1).rolling(56, min_periods=7).std().ffill()
            aware[phase == ph] = ((s - mu) / sd)[phase == ph]
        for z, tag in [(blind, "b"), (aware, "a")]:
            alarm = (z > 1.0).values & ~np.isnan(z.values)
            alarm[:28] = False                          # onboarding period, no alarms
            fa = int((alarm & ~hard).sum()); al = int(alarm.sum()); tp = int((alarm & hard).sum())
            for ph in ["luteal", "follicular"]:
                sel = (phase == ph); sel[:28] = False
                ph_fa[tag][ph] += int((alarm & ~hard & sel).sum())
                if tag == "b": ph_days[ph] += int(sel.sum())
            if tag == "b": fa_blind += fa; al_blind += al; tp_blind += tp
            else: fa_aware += fa; al_aware += al; tp_aware += tp
    weeks = N * (DAYS - 28) / 7
    return {"shift_sd": shift, "risk_ratio": risk_ratio,
            "false_alarms_per_week_blind": round(fa_blind / weeks, 3), "false_alarms_per_week_aware": round(fa_aware / weeks, 3),
            "precision_blind": round(tp_blind / max(al_blind, 1), 3), "precision_aware": round(tp_aware / max(al_aware, 1), 3),
            "fa_per_week_luteal_blind": round(7 * ph_fa["b"]["luteal"] / ph_days["luteal"], 3),
            "fa_per_week_follicular_blind": round(7 * ph_fa["b"]["follicular"] / ph_days["follicular"], 3),
            "fa_per_week_luteal_aware": round(7 * ph_fa["a"]["luteal"] / ph_days["luteal"], 3),
            "fa_per_week_follicular_aware": round(7 * ph_fa["a"]["follicular"] / ph_days["follicular"], 3)}


RATIOS = [1.0, 1.2, 1.5, 2.0, 2.5]   # v1.3: wider grid (reviewer suggestion)
_rr = RES / "phase5b_pmdd_risk_ratio.json"
if _rr.exists():   # v1.2: add the risk ratio measured in the cpass PMDD data (Phase 5b)
    RATIOS.append(round(json.load(open(_rr))["risk_ratio"], 2))
rows = [simulate(s, r) for s in [0.0, 0.25, 0.5, 0.75, 1.0] for r in RATIOS]
res = pd.DataFrame(rows)
res["false_alarm_reduction_pct"] = (100 * (1 - res.false_alarms_per_week_aware / res.false_alarms_per_week_blind)).round(1)
res.to_csv(RES / "phase8_simulation.csv", index=False)
print(res.to_string())

fig, axs = plt.subplots(1, 2, figsize=(11, 3.8)); ax = axs[0]
s1 = res[res.risk_ratio == 1.5]
axs[1].plot(s1.shift_sd, s1.fa_per_week_luteal_blind, marker="o", color="#c23a6b", label="cycle-blind, luteal days")
axs[1].plot(s1.shift_sd, s1.fa_per_week_follicular_blind, marker="o", color="#1f6fae", label="cycle-blind, follicular days")
axs[1].plot(s1.shift_sd, s1.fa_per_week_luteal_aware, marker="s", ls="--", color="#c23a6b", label="cycle-aware, luteal days")
axs[1].plot(s1.shift_sd, s1.fa_per_week_follicular_aware, marker="s", ls="--", color="#1f6fae", label="cycle-aware, follicular days")
axs[1].set_xlabel("luteal shift in resting HR (within-person SD)"); axs[1].set_ylabel("false alarms per week")
axs[1].set_title("Where the false alarms fall (symptom risk x1.5)"); axs[1].legend(fontsize=7)
for r, col in zip(RATIOS, ["#9ba7ba", "#7a3fc2", "#c4620f", "#c23a6b", "#1f6fae", "#1e7d52"]):
    s = res[res.risk_ratio == r]
    ax.plot(s.shift_sd, s.false_alarms_per_week_blind, marker="o", color=col, label=f"cycle-blind, symptom risk x{r}")
    ax.plot(s.shift_sd, s.false_alarms_per_week_aware, marker="s", ls="--", color=col, label=f"cycle-aware, risk x{r}")
ax.set_xlabel("luteal shift in resting HR (within-person SD)"); ax.set_ylabel("false alarms per week")
ax.set_title("Simulation: false alarms with and without cycle awareness"); ax.legend(fontsize=7, ncol=2)
fig.tight_layout(); fig.savefig(FIG / "phase8_simulation.png", dpi=150)
json.dump({"women": N, "days": DAYS, "base_risk": BASE_RISK, "signal_sd": SIGNAL, "alarm_threshold_z": 1.0},
          open(RES / "phase8_settings.json", "w"))
