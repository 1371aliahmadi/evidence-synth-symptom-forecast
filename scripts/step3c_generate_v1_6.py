"""Step 3c: generate synthetic v1.6 in both modes (SYNTHETIC data, not real people).
  data/synthetic/v1_6_fixed/   everyone shares the fixed settings
  data/synthetic/v1_6_random/  each person draws the 'randomise' settings across their ranges (domain randomisation)
Each folder gets persons/daily/truth (.csv + .parquet) and run_info.json with the sha256 of the generator and settings used.
Run (from the project folder): python scripts/step3c_generate_v1_6.py      [--only fixed|random] [--csv-only]
The .parquet files and run_info.json are written first; the .csv copies (for opening in Excel) last.
--csv-only writes the .csv copies from existing .parquet files (if a run was stopped after the parquet step).
"""
import argparse, hashlib, json, sys, time, warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from bw.synth import generator_v1_6 as G

ap = argparse.ArgumentParser(); ap.add_argument("--only", choices=["fixed", "random"]); ap.add_argument("--csv-only", action="store_true")
a = ap.parse_args()
import pandas as pd
sha = {f"bw/synth/{f}": hashlib.sha256((ROOT / "bw" / "synth" / f).read_bytes()).hexdigest()
       for f in ["generator_v1_6.py", "settings_v1_6.yaml"]}
for mode in ["fixed", "random"]:
    if a.only and a.only != mode:
        continue
    out = ROOT / "data" / "synthetic" / f"v1_6_{mode}"
    if a.csv_only:
        for name in ["persons", "daily", "truth"]:
            pd.read_parquet(out / f"{name}.parquet").to_csv(out / f"{name}.csv", index=False)
        print(mode, "csv written", flush=True)
        continue
    t0 = time.time()
    S = G.load_settings()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)        # "mean of empty slice" on skipped check-in days (expected)
        P, D, R = G.generate(S, randomise=(mode == "random"))
    out.mkdir(parents=True, exist_ok=True)
    for name, df in [("persons", P), ("daily", D), ("truth", R)]:
        df.to_parquet(out / f"{name}.parquet", index=False)
    info = {"label": "SYNTHETIC", "generator": "v1.6", "mode": mode, "seed": G.SEED_V16,
            "n_women": int((P.sex == "female").sum()), "n_men": int((P.sex == "male").sum()), "days": int(D.day.max()),
            "rows": {"persons": len(P), "daily": len(D), "truth": len(R)}, "sha256": sha,
            "seconds": round(time.time() - t0, 1)}
    (out / "run_info.json").write_text(json.dumps(info, indent=1))
    print(mode, json.dumps(info), flush=True)
    for name, df in [("persons", P), ("daily", D), ("truth", R)]:
        df.to_csv(out / f"{name}.csv", index=False)
    print(mode, "csv written", flush=True)
