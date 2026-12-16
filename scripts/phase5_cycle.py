"""Phase 5: cycle module.
(a) LifeSnaps: is there a ~monthly rhythm (21-35 days) in women's night skin temperature and resting HR,
    and not in men's? Basis: luteal-phase rise of nocturnal skin temperature (+0.30 C; Maijala et al. 2019,
    BMC Women's Health) and higher sleeping heart rate in the luteal phase (Alzueta et al. 2022).
    Method: Lomb-Scargle periodogram (handles missing nights) on linearly detrended series; per person a
    permutation test (shuffle values over nights, 300x) for the peak power in the 21-35 day band.
(b) MPIS: pain, mood impact and symptom count by menstruation day vs non-menstrual days.
(c) Creighton cycle lengths: realistic lengths and variability (input for the simulation).
Only aggregates are written.
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from scipy.signal import lombscargle
from scipy.stats import mannwhitneyu
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bw.config import DATA_OUT, RES, FIG, RANDOM_SEED
from bw.loaders import load_mpis, load_cycles

rng = np.random.default_rng(RANDOM_SEED)
summary = {}
periods = np.linspace(10, 60, 200)
freqs = 2 * np.pi / periods
band = (periods >= 21) & (periods <= 35)


def band_power(t, v):
    v = v - np.polyval(np.polyfit(t, v, 1), t)
    v = (v - v.mean()) / (v.std() or 1)
    p = lombscargle(t, v, freqs)
    return p[band].max() / p.sum(), periods[np.argmax(p)], p


# ---------------------------------------------------------------- (a) LifeSnaps
ls = pd.read_parquet(DATA_OUT / "daily_lifesnaps.parquet")
rows, curves = [], {"F": [], "M": []}
for sig in ["temp_night", "temp_var", "rhr"]:
    for pid, g in ls.dropna(subset=[sig]).groupby("person_id"):
        if len(g) < 50 or g["sex"].iloc[0] not in ("F", "M"):
            continue
        t = (g["date"] - g["date"].min()).dt.days.values.astype(float)
        v = g[sig].values.astype(float)
        obs, peak, p = band_power(t, v)
        null = [band_power(t, rng.permutation(v))[0] for _ in range(300)]
        pval = (np.sum(np.array(null) >= obs) + 1) / 301
        rows.append({"signal": sig, "sex": g["sex"].iloc[0], "nights": len(g), "band_share": obs,
                     "dominant_period": peak, "p_perm": pval})
        if sig == "temp_night":
            curves[g["sex"].iloc[0]].append(p / p.sum())
per = pd.DataFrame(rows)
agg = []
for sig in ["temp_night", "temp_var", "rhr"]:
    s = per[per.signal == sig]
    f, m = s[s.sex == "F"], s[s.sex == "M"]
    test = mannwhitneyu(f.band_share, m.band_share, alternative="greater") if len(f) and len(m) else None
    agg.append({"signal": sig, "women": len(f), "men": len(m),
                "women_significant_21_35d": int((f.p_perm < 0.05).sum()),
                "men_significant_21_35d": int((m.p_perm < 0.05).sum()),
                "women_median_band_share": round(float(f.band_share.median()), 4) if len(f) else None,
                "men_median_band_share": round(float(m.band_share.median()), 4) if len(m) else None,
                "mannwhitney_women_greater_p": round(float(test.pvalue), 4) if test else None})
agg = pd.DataFrame(agg)
agg.to_csv(RES / "phase5_lifesnaps_rhythm.csv", index=False)
print(agg.to_string())
summary["lifesnaps_rhythm"] = agg.to_dict("records")

fig, ax = plt.subplots(figsize=(7, 3.6))
for sx, col in [("F", "#c23a6b"), ("M", "#1f6fae")]:
    if curves[sx]:
        c = np.array(curves[sx])
        ax.plot(periods, c.mean(0), color=col, label=f"{'women' if sx=='F' else 'men'} (n={len(c)})")
ax.axvspan(21, 35, color="grey", alpha=0.15); ax.text(22, ax.get_ylim()[1] * 0.92, "21-35 days", fontsize=8)
ax.set_xlabel("period (days)"); ax.set_ylabel("share of rhythm power (mean)")
ax.set_title("LifeSnaps: rhythm in night skin temperature"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "phase5_temperature_rhythm.png", dpi=150)

# ---------------------------------------------------------------- (b) MPIS
mp = load_mpis()
mp = mp[mp.get("imputed", 0).fillna(0).astype(str).isin(["0", "False", "0.0"])] if "imputed" in mp else mp
mp["mday"] = pd.to_numeric(mp["menstruation_day"], errors="coerce")
mens = mp["menstruating"].astype(str).str.lower().isin(["1", "true", "1.0", "yes"])
mp["group"] = np.where(mens & mp.mday.between(1, 7), "day " + mp.mday.fillna(0).astype(int).astype(str), "not menstruating")
outc = ["pain", "mood", "symptoms_count"]
for c in outc:
    mp[c] = pd.to_numeric(mp[c], errors="coerce")
tab = mp.groupby("group")[outc].agg(["mean", "count"]).round(2)
tab.to_csv(RES / "phase5_mpis_by_menstruation_day.csv")
print(tab)
summary["mpis_persons"] = int(mp.person_id.nunique())
# person-level: menstrual minus non-menstrual mean pain/mood
pl = mp.assign(m=mens).groupby(["person_id", "m"])[outc].mean().unstack("m")
diff = {c: round(float((pl[(c, True)] - pl[(c, False)]).median()), 2) for c in outc if (c, True) in pl and (c, False) in pl}
summary["mpis_median_person_difference_menstrual_minus_not"] = diff
fig, ax = plt.subplots(figsize=(7, 3.6))
cnt = mp.groupby("group")["pain"].count()
order = [g for g in [f"day {i}" for i in range(1, 8)] if cnt.get(g, 0) >= 5] + ["not menstruating"]  # days with >= 5 real entries
m = mp.groupby("group")[["pain", "mood"]].mean().reindex(order)
ax.plot(range(len(order)), m["pain"], marker="o", color="#c23a6b", label="pain (0-10)")
ax.plot(range(len(order)), m["mood"], marker="o", color="#7a3fc2", label="negative mood impact (0-4)")
ax.set_xticks(range(len(order))); ax.set_xticklabels([o.replace("not menstruating", "not\nmenstr.") for o in order], fontsize=8)
ax.set_title(f"MPIS: symptoms by menstruation day (n={summary['mpis_persons']} women)"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "phase5_mpis_symptoms.png", dpi=150)

# ---------------------------------------------------------------- (c) cycle lengths
cy = load_cycles()
L = pd.to_numeric(cy["cycle_length"], errors="coerce").dropna()
w_sd = cy.groupby("new_id")["cycle_length"].std().dropna()
summary["cycle_lengths"] = {"women": int(cy.new_id.nunique()), "cycles": int(len(L)), "mean": round(float(L.mean()), 1),
                            "median": float(L.median()), "sd": round(float(L.std()), 1),
                            "share_21_35": round(float(L.between(21, 35).mean()), 3),
                            "median_within_woman_sd": round(float(w_sd.median()), 1)}
hist = L.clip(15, 60).value_counts().sort_index()
hist.to_csv(RES / "phase5_cycle_length_hist.csv", header=["count"])
print(summary["cycle_lengths"]); print("MPIS persons", summary["mpis_persons"], "rows", len(mp), summary["mpis_median_person_difference_menstrual_minus_not"])
with open(RES / "phase5_summary.json", "w") as fh:
    json.dump(summary, fh, indent=1, default=str)
