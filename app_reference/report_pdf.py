"""One-page clinician report (PDF) from the daily table, risks and check-ins."""
from __future__ import annotations
import io
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas


def _figure(d: pd.DataFrame, show_risk: bool = False) -> bytes:
    fig, ax = plt.subplots(3, 1, figsize=(7.5, 5.2), sharex=True)
    if "menstruating" in d:
        for a in ax:
            for t in d.loc[d["menstruating"] == 1, "date"]:
                a.axvspan(t, t + pd.Timedelta(days=1), color="#c23a6b", alpha=0.12, lw=0)
    if show_risk and "risk" in d:
        ax[0].plot(d["date"], d["risk"], color="#2f4fd1"); ax[0].set_ylabel("hard-day\nrisk")
    elif "badness" in d:
        # v1.4: the top panel shows her own check-ins (forecasts are experimental and off by default)
        ax[0].plot(d["date"], d["badness"], color="#2f4fd1", lw=0.9, marker=".", ms=3)
        ax[0].set_ylabel("check-in\n(higher=harder)")
    ax[1].plot(d["date"], d.get("sleep_min", pd.Series(dtype=float)) / 60, color="#1f6fae"); ax[1].set_ylabel("sleep (h)")
    ax[2].plot(d["date"], d.get("rhr"), color="#7a3fc2"); ax[2].set_ylabel("resting\nHR")
    for a in ax:
        a.grid(alpha=0.2)
    ax[2].tick_params(axis="x", labelsize=7)
    fig.tight_layout()
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=150); plt.close(fig)
    return buf.getvalue()


def _cycle_figure(d: pd.DataFrame):
    """Check-ins lined up by cycle day (day 1 = first day of the period). Returns PNG bytes or None."""
    if "menstruating" not in d or "badness" not in d or not d["menstruating"].eq(1).any():
        return None
    m = d["menstruating"].fillna(0).astype(int)
    onset = (m == 1) & (m.shift(1, fill_value=0) == 0)
    if onset.sum() < 1:
        return None
    last = d["date"].where(onset).ffill()
    cd = ((d["date"] - last).dt.days + 1).where(last.notna())
    t = pd.DataFrame({"cd": cd, "b": d["badness"]}).dropna()
    t = t[t.cd <= 35]
    if len(t) < 10:
        return None
    g = t.groupby("cd")["b"].agg(["mean", "count"])
    fig, ax = plt.subplots(figsize=(7.5, 2.4))
    ax.axhline(t["b"].mean(), color="#888888", lw=0.8, ls="--", label="her average")
    ax.bar(g.index, g["mean"] - t["b"].mean(), bottom=t["b"].mean(), color="#2f4fd1", alpha=0.75, width=0.8)
    ax.set_xlabel("cycle day (1 = first day of period)"); ax.set_ylabel("check-in\n(higher = harder)")
    ax.set_xlim(0.3, 35.7); ax.grid(alpha=0.2); ax.legend(fontsize=7, loc="upper right")
    ax.set_title(f"Check-ins by cycle day ({int(onset.sum())} period start(s) logged; bars with few days are uncertain)", fontsize=8)
    fig.tight_layout(); buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=150); plt.close(fig)
    return buf.getvalue()


def _screening_page(c, d: pd.DataFrame, scr: dict, W, H):
    """Page: ADHD screening results (questionnaires, tap test) + watch context. Suggestions only."""
    from reportlab.lib.utils import simpleSplit
    y = H - 2 * cm
    c.setFont("Helvetica-Bold", 14); c.drawString(2 * cm, y, "ADHD screening - for discussion, not a diagnosis"); y -= 0.8 * cm

    def para(txt, font="Helvetica", size=9.5, indent=2.0):
        nonlocal y
        c.setFont(font, size)
        for part in simpleSplit(txt, font, size, W - (indent + 2.2) * cm):
            c.drawString(indent * cm, y, part); y -= 0.42 * cm

    c.setFont("Helvetica-Bold", 11); c.drawString(2 * cm, y, "Questionnaires"); y -= 0.5 * cm
    if "asrs6" in scr:
        para(f"- ASRS v1.1 6-question screener ({scr.get('asrs6_date', '')}): {scr['asrs6']} of 6 marks in the shaded boxes "
             f"({'at or above' if scr['asrs6'] >= 4 else 'below'} the form's cut-off of 4).")
    if scr.get("asrs18"):
        para(f"- ASRS 18-item total: {scr['asrs18']} / 72" + (f"; WURS-25 total: {scr['wurs']} / 100" if scr.get("wurs") else "") + ".")
    r = scr.get("last_result")
    if r:
        para(f"- Research model estimate: {r['p']:.0%} among {r['group']}. Logistic regression on {r['n']} adults referred for "
             f"psychiatric assessment (HYPERAKTIV, Norway; ADHD vs other diagnoses); cross-validated AUROC {r['auroc']:.2f} "
             f"[{r['ci95'][0]:.2f}-{r['ci95'][1]:.2f}]. The questionnaires may have informed the study's diagnoses.")
        for w in r["why"]:
            para("  " + w, size=9)
    if not ("asrs6" in scr or scr.get("asrs18")):
        para("- Not completed.")
    y -= 0.3 * cm
    c.setFont("Helvetica-Bold", 11); c.drawString(2 * cm, y, "Tap test (shortened SART, experimental, no norms)"); y -= 0.5 * cm
    taps = scr.get("taps", [])
    if taps:
        for t in taps[-5:]:
            para(f"- {t['finished_at'][:16].replace('T', ' ')}: pressed on 3 in {t['commission_errors']}/{t['nogo_trials']}, "
                 f"missed {t['omission_errors']}/{t['go_trials']}, mean speed {t['mean_rt_ms']} ms, spread {t['rt_sd_ms']} ms.")
        para("Robertson et al. 1997 task design, 72 scored trials; our own implementation, not validated against a clinical test.",
             "Helvetica-Oblique", 8.5)
    else:
        para("- Not done.")
    y -= 0.3 * cm
    c.setFont("Helvetica-Bold", 11); c.drawString(2 * cm, y, "Watch context (last 90 days; not used in the estimate)"); y -= 0.5 * cm
    if "sleep_min" in d and d["sleep_min"].notna().sum() >= 14:
        txt = f"- Sleep: median {d['sleep_min'].median() / 60:.1f} h; night-to-night spread (SD) {d['sleep_min'].std() / 60:.1f} h"
        if "sleep_onset_h" in d and d["sleep_onset_h"].notna().sum() >= 14:
            txt += f"; bedtime spread (SD) {d['sleep_onset_h'].std():.1f} h"
        para(txt + ".")
    if "steps" in d and d["steps"].notna().sum() >= 14:
        para(f"- Steps: median {d['steps'].median():,.0f} per day; day-to-day spread (SD) {d['steps'].std():,.0f}.")
    if "rhr" in d and d["rhr"].notna().sum() >= 14:
        para(f"- Resting heart rate: median {d['rhr'].median():.0f} bpm.")
    para("In the same study, 7 days of wrist activity and heart data did not separate ADHD from other diagnoses "
         "(cross-validated AUROC 0.37), so these numbers describe daily life only.", "Helvetica-Oblique", 8.5)
    y -= 0.3 * cm
    para("Generated by Brain Weather (research prototype). Screening suggests whether an assessment may be worth it; "
         "it cannot confirm or rule out ADHD.", "Helvetica-Oblique", 8.5)
    c.showPage()


def build_report(d: pd.DataFrame, name: str = "User", show_risk: bool = False, flags: list | None = None,
                 screening: dict | None = None) -> bytes:
    d = d.sort_values("date").tail(90).copy()
    buf = io.BytesIO(); c = canvas.Canvas(buf, pagesize=A4); W, H = A4
    y = H - 2 * cm
    c.setFont("Helvetica-Bold", 15); c.drawString(2 * cm, y, "Brain Weather - summary for your clinician")
    y -= 0.6 * cm; c.setFont("Helvetica", 9)
    c.drawString(2 * cm, y, f"{name} · {d['date'].min():%d %b %Y} to {d['date'].max():%d %b %Y} · {len(d)} days")
    y -= 0.9 * cm
    lines = []
    if d.get("sleep_min") is not None and d["sleep_min"].notna().any():
        lines.append(f"Sleep: median {d['sleep_min'].median()/60:.1f} h; bedtime variability (SD) "
                     f"{d['sleep_onset_h'].std():.1f} h" if "sleep_onset_h" in d else f"Sleep: median {d['sleep_min'].median()/60:.1f} h")
    if "rhr" in d and d["rhr"].notna().any():
        lines.append(f"Resting heart rate: median {d['rhr'].median():.0f} bpm")
    if "badness" in d and d["badness"].notna().any():
        hard = d["badness"] > d["badness"].quantile(0.8)
        lines.append(f"Check-ins: {int(d['badness'].notna().sum())} days answered; {int(hard.sum())} rated as hard days")
        if "menstruating" in d and d["menstruating"].eq(1).any():
            m = d.loc[d["menstruating"] == 1, "badness"].mean(); o = d.loc[d["menstruating"] != 1, "badness"].mean()
            lines.append(f"Cycle: check-in difficulty during menstruation {m:+.2f} vs other days {o:+.2f} (higher = harder)")
    if show_risk and "risk" in d:
        lines.append(f"Forecast alerts shown: {int(d.get('alert', pd.Series(0)).sum())} in this period")
        if "menstruating" in d and d["menstruating"].eq(1).any() and "alert" in d:
            m = d["menstruating"] == 1
            a_m = 7 * d.loc[m, "alert"].mean(); a_o = 7 * d.loc[~m, "alert"].mean()
            lines.append(f"Alerts per week: menstruation days {a_m:.1f} vs other days {a_o:.1f} "
                         "(compare with check-ins before reading a cycle pattern into alerts)")
    if "medication" in d and d["medication"].notna().any():
        vc = d["medication"].value_counts()
        lines.append("ADHD medication (check-ins): " + ", ".join(f"{k} {v} d" for k, v in vc.items()))
    comp = [f"{lab} {100 * d[col].notna().mean():.0f}%" for col, lab in
            [("sleep_min", "sleep"), ("rhr", "resting HR"), ("steps", "steps"), ("badness", "check-ins")] if col in d]
    if comp:
        lines.append("Data completeness (share of days): " + ", ".join(comp))
    if flags:
        lines.append(f"Health check: {len(flags)} point(s) to discuss - see page 2 (suggestions with reasons, not diagnoses)")
    if screening and (screening.get("asrs6") is not None or screening.get("asrs18") or screening.get("taps")):
        lines.append("ADHD screening results (questionnaires, tap test): see the last page")
    c.setFont("Helvetica", 10)
    for ln in lines:
        c.drawString(2 * cm, y, "• " + ln); y -= 0.55 * cm
    cyc = _cycle_figure(d)
    h = 9.5 if cyc else 11.5
    img = ImageReader(io.BytesIO(_figure(d, show_risk)))
    c.drawImage(img, 2 * cm, y - h * cm, width=17 * cm, height=h * cm, preserveAspectRatio=True)
    y -= (h + 0.4) * cm
    if cyc:
        c.drawImage(ImageReader(io.BytesIO(cyc)), 2 * cm, y - 5.4 * cm, width=17 * cm, height=5.4 * cm, preserveAspectRatio=True)
        y -= 5.8 * cm
    c.setFont("Helvetica-Oblique", 8)
    for ln in ["Pink bands = logged menstruation days." + (" Risk = experimental estimate that the next day is a hard day." if show_risk else ""),
               "Research prototype (v1.4). Not a medical device and not a diagnosis. Patterns are for discussion only."]:
        c.drawString(2 * cm, y, ln); y -= 0.4 * cm
    c.showPage()
    if flags:
        from reportlab.lib.utils import simpleSplit
        y = H - 2 * cm
        c.setFont("Helvetica-Bold", 14); c.drawString(2 * cm, y, "Health check - points worth discussing"); y -= 0.6 * cm
        c.setFont("Helvetica-Oblique", 8.5)
        c.drawString(2 * cm, y, "Generated from the user's own data with published rules, validated questionnaires or calibrated "
                                "research models. Not diagnoses."); y -= 0.8 * cm
        for f in flags:
            if y < 4 * cm:
                c.showPage(); y = H - 2 * cm
            prob = f" - model estimate {f['probability']:.0%}" if f.get("probability") is not None else ""
            c.setFont("Helvetica-Bold", 11); c.drawString(2 * cm, y, f"{f['condition']} ({f['level']}){prob}"); y -= 0.5 * cm
            c.setFont("Helvetica", 9.5)
            for r in f["reasons"]:
                for part in simpleSplit("- " + r, "Helvetica", 9.5, W - 4.5 * cm):
                    c.drawString(2.3 * cm, y, part); y -= 0.42 * cm
            c.setFont("Helvetica-Oblique", 8.5)
            for part in simpleSplit(f"Evidence: {f['evidence']}. Source: {f['source']}.", "Helvetica-Oblique", 8.5, W - 4.5 * cm):
                c.drawString(2.3 * cm, y, part); y -= 0.38 * cm
            y -= 0.35 * cm
        c.showPage()
    if screening and (screening.get("asrs6") is not None or screening.get("asrs18") or screening.get("taps")):
        _screening_page(c, d, screening, W, H)
    c.save()
    return buf.getvalue()
