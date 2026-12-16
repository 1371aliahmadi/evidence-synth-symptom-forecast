"""Step 3g: generate synthetic v1.7 in both modes (SYNTHETIC data, not real people). Same procedure as step3c_generate_v1_6.py.
  data/synthetic/v1_7_fixed/   everyone shares the fixed settings
  data/synthetic/v1_7_random/  each person draws the 'randomise' settings across their ranges (domain randomisation)
Needs first: scripts/step3e_femstate_sorebreasts.py and scripts/step3f_calibrate_v1_7.py (their JSON files are read by the generator).
Each folder gets persons/daily/truth (.parquet first, then .csv) and run_info.json with the sha256 of the generator, the settings
and the two input files.
Run (from the project folder): python scripts/step3g_generate_v1_7.py      [--only fixed|random] [--csv-only]
"""
import argparse, hashlib, json, sys, time, warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from bw.synth import generator_v1_7 as G

ap = argparse.ArgumentParser(); ap.add_argument("--only", choices=["fixed", "random"]); ap.add_argument("--csv-only", action="store_true")
a = ap.parse_args()
import pandas as pd
files = ["bw/synth/generator_v1_7.py", "bw/synth/settings_v1_7.yaml", "reports/results/step3e_femstate_sorebreasts.json",
         "reports/results/step3f_calibrate_v1_7.json"]
missing = [f for f in files if not (ROOT / f).exists()]
if missing:
    sys.exit(f"missing {missing}: run step3e and step3f first")
sha = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files}
for mode in ["fixed", "random"]:
    if a.only and a.only != mode:
        continue
    out = ROOT / "data" / "synthetic" / f"v1_7_{mode}"
    if a.csv_only:
        for name in ["persons", "daily", "truth"]:
            pd.read_parquet(out / f"{name}.parquet").to_csv(out / f"{name}.csv", index=False)
        print(mode, "csv written", flush=True)
        continue
    t0 = time.time()
    S = G.load_settings()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)        # "mean of empty slice" on skipped check-in days (expected)
        P, D, R = G.generate(S, randomise=(mode == "random"), root=ROOT)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in [("persons", P), ("daily", D), ("truth", R)]:
        df.to_parquet(out / f"{name}.parquet", index=False)
    info = {"label": "SYNTHETIC", "generator": "v1.7", "mode": mode, "seed": G.SEED_V17,
            "n_women": int((P.sex == "female").sum()), "n_men": int((P.sex == "male").sum()), "days": int(D.day.max()),
            "rows": {"persons": len(P), "daily": len(D), "truth": len(R)}, "sha256": sha,
            "seconds": round(time.time() - t0, 1)}
    (out / "run_info.json").write_text(json.dumps(info, indent=1))
    print(mode, json.dumps(info), flush=True)
    for name, df in [("persons", P), ("daily", D), ("truth", R)]:
        df.to_csv(out / f"{name}.csv", index=False)
    print(mode, "csv written", flush=True)
