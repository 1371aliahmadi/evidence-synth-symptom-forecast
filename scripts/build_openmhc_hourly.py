"""v1.1 Phase 2b: daily sleep, steps, activity and night heart rate for OpenMHC users, from the hourly release
(daily_hourly_hf: 19 channels x 24 hours per day; channel order = OpenMHC paper, Table 6; mask 1 = missing).
Channels used: 3 watch steps, 5 heart rate (beats/s), 6 active energy, 7 asleep (fraction of hour).
Only users with >= MIN_LABELLED_DAYS happiness ratings are processed (forecasting); output stays in data/interim/.
Usage: python scripts/build_openmhc_hourly.py <file_index 0-8 | combine>
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.compute as pc
from bw.config import DATA_OUT, HACKATHON, MIN_LABELLED_DAYS

HF = HACKATHON / "openmhc" / "data" / "processed" / "daily_hourly_hf"
PARTS = DATA_OUT / "openmhc_hourly_parts"; PARTS.mkdir(exist_ok=True)
base = pd.read_parquet(DATA_OUT / "daily_openmhc.parquet")
cnt = base.groupby("person_id")["badness"].count()
USERS = set(cnt[cnt >= MIN_LABELLED_DAYS].index.str.replace("openmhc_", "", regex=False))


def process(i):
    f = sorted(HF.glob("data-*.arrow"))[i]
    rows = []
    with pa.memory_map(str(f)) as src:
        for b in pa.ipc.open_stream(src):
            keep = pc.is_in(b.column("user_id"), value_set=pa.array(list(USERS)))
            b = b.filter(keep)
            if b.num_rows == 0:
                continue
            V = np.array(b.column("values").to_pylist(), dtype=np.float32)
            M = np.array(b.column("mask").to_pylist(), dtype=np.float32)
            V[M > 0] = np.nan
            for k, (u, d) in enumerate(zip(b.column("user_id").to_pylist(), b.column("date").to_pylist())):
                v = V[k]
                steps_obs = np.sum(~np.isnan(v[3]))
                hr = v[5] * 60.0
                rows.append({"user_id": u, "date": d,
                             "steps": np.nansum(v[3]) if steps_obs >= 12 else np.nan,
                             "active_energy": np.nansum(v[6]) if np.sum(~np.isnan(v[6])) >= 12 else np.nan,
                             "hr_night": np.nanmean(hr[0:6]) if np.sum(~np.isnan(hr[0:6])) >= 3 else np.nan,
                             **{f"asleep_{h}": v[7, h] for h in range(24)}})
    out = pd.DataFrame(rows)
    out.to_parquet(PARTS / f"part_{i}.parquet", index=False)
    print(f.name, len(out), "user-days", out["user_id"].nunique() if len(out) else 0, "users")


def combine():
    d = pd.concat([pd.read_parquet(p) for p in sorted(PARTS.glob("part_*.parquet"))], ignore_index=True)
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    d = d.sort_values(["user_id", "date"]).drop_duplicates(["user_id", "date"])
    A = [f"asleep_{h}" for h in range(24)]
    # night for wake date D = hours 18-23 of D-1 + hours 0-11 of D
    prev = d.groupby("user_id")[A].shift(1)
    prev_ok = (d["date"] - d.groupby("user_id")["date"].shift(1)).dt.days.eq(1)
    eve = prev[[f"asleep_{h}" for h in range(18, 24)]].where(prev_ok, np.nan).values
    morn = d[[f"asleep_{h}" for h in range(0, 12)]].values
    night = np.concatenate([eve, morn], axis=1)                 # 18 hours, from 18:00 (index 0) to 11:00
    obs = np.sum(~np.isnan(night), axis=1)
    d["sleep_min"] = np.where(obs >= 12, np.nansum(night, axis=1) * 60, np.nan)
    onset_idx = np.argmax(np.nan_to_num(night) > 0.5, axis=1).astype(float)
    onset_idx[(np.nan_to_num(night) > 0.5).sum(axis=1) == 0] = np.nan
    d["sleep_onset_h"] = np.where(obs >= 12, onset_idx - 6, np.nan)   # index 6 = midnight
    d.loc[d["sleep_min"] < 60, ["sleep_min", "sleep_onset_h"]] = np.nan  # watch not worn at night
    d["person_id"] = "openmhc_" + d["user_id"].astype(str)
    hourly = d[["person_id", "date", "steps", "active_energy", "hr_night", "sleep_min", "sleep_onset_h"]]
    m = base[base.person_id.isin("openmhc_" + pd.Series(list(USERS)))].drop(columns=["steps", "sleep_min", "sleep_onset_h"], errors="ignore")
    m = m.merge(hourly, on=["person_id", "date"], how="outer")
    m["dataset"] = "openmhc_hourly"; m["sex"] = m.groupby("person_id")["sex"].transform(lambda s: s.ffill().bfill())
    m["active_min"] = m["active_energy"]          # activity proxy (kcal), z-scored within person like the others
    m["hrv_type"] = "sdnn"
    m.to_parquet(DATA_OUT / "daily_openmhc_hourly.parquet", index=False)
    cov = {c: round(float(m[c].notna().mean()), 3) for c in ["rhr", "hrv", "steps", "sleep_min", "sleep_onset_h", "hr_night", "badness"]}
    print("persons", m.person_id.nunique(), "rows", len(m), "coverage", cov)
    json.dump(cov, open(DATA_OUT / "openmhc_hourly_coverage.json", "w"))


if __name__ == "__main__":
    combine() if sys.argv[1] == "combine" else process(int(sys.argv[1]))
