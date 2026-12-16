"""Step 4a: daily table from the Finnish loneliness dataset (Dryad doi 10.5061/dryad.qz612jmrn, CC0; 39 adults, 28 days).
Reads the nested zip in place (no unpacking): Oura daily values, daily EMA ratings (0-10) and phone screen events.
Real data: stays on the laptop. Output: data/interim/daily_finnish.parquet (one row per person-day).
Run (resumable, one person at a time): python scripts/step4a_load_finnish.py        then   python scripts/step4a_load_finnish.py combine

Mapping and assumptions (stated, not verified against the Oura docs):
- Timestamps are shifted by a random offset per the README; dates = local Finnish time approximated as UTC+2.
- The Oura row date is used as the day of the sleep summary (the night ending that morning). Assumption.
- Oura units: sleep durations and latency in seconds; bedtime_start_delta in seconds from midnight.
- Screen: unlocks per day (status 3) and screen-on minutes (on/unlock -> next off/lock, each episode capped at 2 h).
"""
import sys, zipfile, io, json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT.parent / "datasets" / "finnish_Dataset" / "doi_10_5061_dryad_qz612jmrn__v20251128.zip"
OUT = ROOT / "data" / "interim"; PARTS = OUT / "finnish_parts"; PARTS.mkdir(parents=True, exist_ok=True)
TZ = pd.Timedelta(hours=2)
OURA = {"OURA_sleep_hr_lowest": "rhr", "OURA_sleep_rmssd": "hrv", "OURA_sleep_total": "sleep_min", "OURA_sleep_efficiency": "sleep_eff",
        "OURA_sleep_bedtime_start_delta": "sleep_onset_h", "OURA_activity_steps": "steps", "OURA_sleep_temperature_delta": "temp_night",
        "OURA_sleep_breath_average": "resp_rate", "OURA_sleep_onset_latency": "sleep_latency_min", "OURA_sleep_wake_up_count": "wakeups",
        "OURA_activity_high": "act_high", "OURA_activity_medium": "act_medium", "OURA_activity_inactive": "sedentary_min",
        "OURA_readiness_score": "oura_readiness"}


def day(ts):
    return (pd.to_datetime(ts, unit="ms") + TZ).dt.normalize()


def person(iz, names, pid):
    rows = []
    o = [n for n in names if n.startswith(f"{pid}/Oura/") and n.endswith(".csv")]
    if o:
        cols = ["timestamp"] + list(OURA)
        d = pd.read_csv(iz.open(o[0]), usecols=lambda c: c in cols, low_memory=False)
        d["date"] = day(d.timestamp)
        g = d.drop(columns="timestamp").groupby("date").first().rename(columns=OURA)
        for c in ["sleep_min", "sleep_latency_min"]:
            if c in g: g[c] = g[c] / 60
        if "sleep_onset_h" in g: g["sleep_onset_h"] = g["sleep_onset_h"] / 3600
        if {"act_high", "act_medium"} <= set(g): g["active_min"] = g.act_high + g.act_medium
        rows.append(g.drop(columns=[c for c in ["act_high", "act_medium"] if c in g]))
    e = [n for n in names if n.startswith(f"{pid}/Surveys/ema_data")]
    if e:
        d = pd.read_csv(iz.open(e[0]))
        d["date"] = day(d.timestamp)
        rows.append(d.groupby("date")[["lonely", "connect", "isolate", "positive", "negative"]].mean().add_prefix("lab_"))
    s = [n for n in names if n == f"{pid}/Aware/screen.csv"]
    if s:
        d = pd.read_csv(iz.open(s[0])).sort_values("timestamp")
        t = pd.to_datetime(d.timestamp, unit="ms") + TZ
        on = d.screen_status.isin([1, 3]).to_numpy(); off = d.screen_status.isin([0, 2]).to_numpy()
        t = t.reset_index(drop=True)
        off_t = t.where(pd.Series(off)).bfill().shift(-1)            # time of the next off/lock event
        mins = ((off_t - t).dt.total_seconds() / 60).where(pd.Series(on)).clip(upper=120)
        x = pd.DataFrame({"date": t.dt.normalize(), "unlock": (d.screen_status == 3).to_numpy(), "on_min": mins.to_numpy()})
        rows.append(x.groupby("date").agg(screen_unlocks=("unlock", "sum"), screen_on_min=("on_min", "sum")))
    if not rows:
        return None
    g = pd.concat(rows, axis=1).reset_index().rename(columns={"index": "date"})
    g.insert(0, "person_id", pid)
    return g


if __name__ == "__main__":
    z = zipfile.ZipFile(ZIP); iz = zipfile.ZipFile(z.open("Loneliness_Dataset_Nov10.zip"))
    names = [x.filename for x in iz.infolist()]
    pids = sorted({n.split("/")[0] for n in names if n.startswith("Participant_")}, key=lambda p: int(p.split("_")[1]))
    if len(sys.argv) > 1 and sys.argv[1] == "combine":
        d = pd.concat([pd.read_parquet(f) for f in sorted(PARTS.glob("*.parquet"))], ignore_index=True)
        # cleaning: active/sedentary minutes above 1,440 per day are impossible -> those people's activity minutes set to missing
        bad = d.loc[(d.active_min > 1440) | (d.sedentary_min > 1440), "person_id"].unique().tolist()
        d.loc[d.person_id.isin(bad), ["active_min", "sedentary_min"]] = np.nan
        # 'isolate' is dropped: its wording is not in the release and it correlates positively with 'connect'
        # (within-person r = +0.35), so its direction is unknown
        d = d.drop(columns=["lab_isolate"])
        d.to_parquet(OUT / "daily_finnish.parquet", index=False)
        info = {"people": int(d.person_id.nunique()), "rows": len(d), "activity_minutes_set_missing_for": bad,
                "non_missing": {c: int(d[c].notna().sum()) for c in d.columns if c not in ("person_id", "date")}}
        (ROOT / "reports" / "results" / "step4a_finnish_loaded.json").write_text(json.dumps(info, indent=1))
        print(json.dumps(info, indent=1))
    else:
        import time; t0 = time.time()
        for pid in pids:
            f = PARTS / f"{pid}.parquet"
            if f.exists():
                continue
            g = person(iz, names, pid)
            if g is not None:
                g.to_parquet(f, index=False)
            print(pid, None if g is None else g.shape, round(time.time() - t0), "s", flush=True)
            if time.time() - t0 > 150:
                print("stopping for this call; run again to continue"); break
