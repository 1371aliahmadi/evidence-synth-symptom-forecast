"""Master report figures (aggregates only; no raw data is read). Usage: python scripts/report_figures.py
  fig_flow.png      project flow: real data -> synthetic data -> models -> app (text only)
  fig_q1_real.png   Q1a / Q1b winners vs "like today" per held-out real dataset (gain in AUROC, 95% CI)
                    from reports/results/step4b_gpu_real_<dataset>.json
  fig_checks.png    checks with known truth (synthetic v1.7, bench people) from reports/results/step4c_checks_v1_7_fixed.json
Output: reports/figures/report/"""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
ROOT = Path(__file__).resolve().parents[1]; RES = ROOT / "reports" / "results"; OUT = ROOT / "reports" / "figures" / "report"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 8,
                     "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "savefig.dpi": 300, "savefig.bbox": "tight"})
NAMES = {"pmdata": "PMData", "lifesnaps": "LifeSnaps", "ifh": "IFH Affect", "openmhc_hourly": "OpenMHC", "femstate": "fem-state", "relax": "RELAX"}
BLUE, GREY = "#2b5c9e", "#8a8a8a"


def flow():
    fig, ax = plt.subplots(figsize=(7.2, 2.3)); ax.set_axis_off(); ax.set_xlim(0, 100); ax.set_ylim(0, 30)
    boxes = [("Real data\n6 datasets\n+ HYPERAKTIV\n(Nov 2026)", 1), ("Papers +\nreal-data\naggregates\n(settings)", 21),
             ("Synthetic data\nv1.5 -> v1.7\n2,000 women\n+ 1,000 men", 41), ("Model\ncomparison\n(winner per\nquestion)", 61),
             ("App concept\n+ doctor\nreport\n(Q1-Q13)", 81)]
    for txt, x in boxes:
        ax.add_patch(FancyBboxPatch((x, 6), 17, 18, boxstyle="round,pad=0.6", fc="#eef3fa", ec=BLUE, lw=0.8))
        ax.text(x + 8.5, 15, txt, ha="center", va="center", fontsize=8, linespacing=1.3)
    for x in (18.6, 38.6, 58.6, 78.6):
        ax.annotate("", xy=(x + 2.2, 15), xytext=(x, 15), arrowprops=dict(arrowstyle="->", color=GREY, lw=1))
    ax.annotate("", xy=(69.5, 24.8), xytext=(9.5, 24.8), arrowprops=dict(arrowstyle="->", color=GREY, lw=0.8, connectionstyle="arc3,rad=-0.12"))
    ax.text(40, 29.3, "real data also test the models (leave one dataset out)", ha="center", fontsize=7, color="#444444")
    fig.savefig(OUT / "fig_flow.png"); plt.close(fig)


def q1():
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for ax, (task, model, label) in zip(axs, [("t1", "R_tabpfn_v3", "Q1a hard day tomorrow: TabPFN v3"),
                                              ("any3", "H_stack", "Q1b hard day in the next 3 days: stack")]):
        rows = []
        for n in NAMES:
            m = json.loads((RES / f"step4b_gpu_real_{n}.json").read_text())[task]["models"][model]
            rows.append((NAMES[n], m["gain_vs_rule"], m["gain_ci95"]))
        above = sum(r[2][0] > 0 for r in rows)
        for i, (n, g, (lo, hi)) in enumerate(rows):
            c = BLUE if lo > 0 else GREY
            ax.plot([lo, hi], [i, i], color=c, lw=1.4); ax.plot(g, i, "o", color=c, ms=4.5)
        ax.axvline(0, color="#777777", lw=0.6); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows]); ax.invert_yaxis()
        ax.set_xlabel('AUROC gain over "like today" (95% CI)'); ax.set_title(f"{label}\nCI above 0 on {above} of {len(rows)} held-out datasets")
        ax.margins(x=0.08)
    fig.tight_layout(w_pad=2); fig.savefig(OUT / "fig_q1_real.png"); plt.close(fig)


def checks():
    d = json.loads((RES / "step4c_checks_v1_7_fixed.json").read_text()); T = d["trends"]
    rows = [("Q6 links, per person", d["q6_summary"]["linked"]["flagged_p05"], d["q6_summary"]["null"]["flagged_p05"]),
            ("Q5 medication x cycle", d["q5"]["found_in_affected"], d["q5"]["false_in_not_affected"]),
            ("Trend: restless +1 point", T["restless_impulsive"]["2_weeks"]["found_in_shifted"], T["restless_impulsive"]["2_weeks"]["false_in_unshifted"]),
            ("Trend: overload +1 point", T["sensory_overload"]["2_weeks"]["found_in_shifted"], T["sensory_overload"]["2_weeks"]["false_in_unshifted"]),
            ("Trend: sleep -30 min", T["sleep_min"]["2_weeks"]["found_in_shifted"], T["sleep_min"]["2_weeks"]["false_in_unshifted"])]
    fig, ax = plt.subplots(figsize=(7.2, 2.6)); y = range(len(rows)); h = 0.36
    ax.barh([i - h / 2 for i in y], [r[1] * 100 for r in rows], h, color=BLUE, label="found (effect is really there)")
    ax.barh([i + h / 2 for i in y], [r[2] * 100 for r in rows], h, color="#c9c9c9", label="false alarm (no effect)")
    for i, r in enumerate(rows):
        ax.text(r[1] * 100 + 0.8, i - h / 2, f"{r[1]*100:.1f}%", va="center", fontsize=7); ax.text(r[2] * 100 + 0.8, i + h / 2, f"{r[2]*100:.1f}%", va="center", fontsize=7)
    ax.set_yticks(list(y)); ax.set_yticklabels([r[0] for r in rows]); ax.invert_yaxis(); ax.set_xlabel("% of people (trends: within 2 weeks)")
    ax.set_xlim(0, 52); ax.legend(loc="lower right")
    ax.set_title(f"SYNTHETIC v1.7, {d['people']} bench people: clear check-in trends are found, Q5 and per-person Q6 links are not")
    fig.savefig(OUT / "fig_checks.png"); plt.close(fig)


if __name__ == "__main__":
    flow(); q1(); checks(); print("saved:", sorted(p.name for p in OUT.glob("*.png")))
